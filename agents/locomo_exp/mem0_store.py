"""Mem0（"Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory"）的复现实现，用于 LoCoMo 评测。

核心流程（按论文）：对话按"消息对"增量处理，每一对依次经过两个阶段：
  抽取阶段：LLM 读取 (对话摘要 S, 最近 m=10 条消息, 最新消息对)，抽取候选事实；
  更新阶段：对每个候选事实，用向量检索取回 s=10 条最相似的已有记忆，连同候选事实交给 LLM，
            由它为每个事实选择 ADD / UPDATE / DELETE / NOOP 并执行。
  摘要 S 由异步摘要模块定期刷新（这里每 summary_every 个消息对刷新一次，抽取时用的是上次刷新的结果）。
图变体 Mem0g（graph=True）：额外抽取 (源实体, 关系, 目标实体) 三元组存入图；新三元组入库前做冲突检测，
  被新信息取代的旧关系标记为失效（保留而不删除，便于时间推理）；检索时同时做"实体为中心"和"语义三元组"匹配。

与 LoCoMo 评测相配的设置：LoCoMo 是两个真人对话，没有 user/assistant。仿照 Mem0 官方评测的做法，
  给每位说话人各建一个记忆库（per_speaker=True）：该库只从"本人"的发言里抽取事实，对方的发言作为上下文；
  回答时同时检索两个库。per_speaker=False 则合并成一个库，从双方发言抽取（调用量约减半）。

与论文/官方实现的差异：
  - 论文的更新阶段是工具调用；这里用行文本操作（ADD: ... / UPDATE <序号>: ... / DELETE <序号> / NOOP），小模型更稳。
  - 相似记忆在提示词里用 0..n-1 的序号代替真实 id（Mem0 同样用整数映射以避免模型编造 id）。
  - 没有可比对的相似记忆时直接 ADD，不再调用 LLM；更新阶段输出无法解析时退化为全部 ADD，避免丢信息。
  - 默认不把相对时间（"yesterday"）换算成绝对日期，这是 Mem0 原有行为；resolve_dates=True 是本项目额外的改进，可作消融。
  - 本实现对应论文版本。论文发表后 Mem0 的开源版本已改为单次 ADD-only 抽取，并把图记忆移出开源 SDK，
    所以这里复现的是论文里的算法，而不是最新的产品行为。
"""
from __future__ import annotations

import base64
import json
import logging
import re
from collections import Counter, deque
from pathlib import Path

import numpy as np

from managed_store import annotate_dates
from schemas import Turn
from stores import BaseMemoryStore
from timeutil import fmt_date, parse_session_date

try:
    from tqdm import tqdm
except ImportError:  # 没装 tqdm 时退化为普通迭代
    tqdm = None  # type: ignore[assignment]

logger = logging.getLogger("locomo_exp")

PROMPT_VERSION = "v1"

EXTRACT_SYSTEM = """You extract memorable facts from a conversation to build a long-term memory {about}.
You get a running summary of the conversation, the most recent messages (context only) and the latest message pair.
{scope}
Each fact is ONE short, self-contained English sentence. {naming} Keep concrete details (names, places, titles, numbers, plans, preferences, relationships, events) and any time phrase exactly as said (e.g. "yesterday", "last Friday").
Output one fact per line, each starting with "FACT: ". If there is nothing worth remembering, output NONE."""
SUMMARY_SYSTEM = ("You maintain a running summary of a long conversation between two people. Update the current summary "
                  "with the new messages in 4-6 sentences. Keep names, places, dates and key events. Output the summary only.")
UPDATE_SYSTEM = """You manage a memory store. You get the existing memories (each with an integer id in brackets) and numbered new candidate facts.
For each candidate fact choose exactly one operation and output it on its own line:
ADD: <the fact>   (the fact is not covered by any existing memory)
UPDATE <id>: <the rewritten memory that merges the old memory with the new information>   (the fact adds detail to or refines an existing memory)
DELETE <id>   (an existing memory is contradicted by the new fact; also output ADD for the new fact)
NOOP   (the fact is already covered; no change)
Output the operations only."""
TRIPLET_SYSTEM = """Extract relationship triplets {about} from the latest message pair.
{scope}
Output one triplet per line in exactly this format: <source> | <relation> | <destination>
Use entity names ({naming}); relations are short lowercase verb phrases joined by underscores (e.g. works_at, plays, lives_in, adopted); destinations are entities or short values. Output NONE if there is nothing."""
CONFLICT_SYSTEM = """You maintain a knowledge graph. You get the existing relations (each with an integer id in brackets) and the new relations.
List the ids of existing relations that are contradicted or made obsolete by the new relations, one per line as "OBSOLETE <id>".
Output NONE if no existing relation is affected."""

_FACT_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])?\s*(?:FACT\s*:\s*)(.+?)\s*$", re.I)
_UPD_RE = re.compile(r"^\s*(?:[-*]\s*)?UPDATE\s*\[?(\d+)\]?\s*:\s*(.+?)\s*$", re.I)
_DEL_RE = re.compile(r"^\s*(?:[-*]\s*)?DELETE\s*\[?(\d+)\]?\s*$", re.I)
_ADD_RE = re.compile(r"^\s*(?:[-*]\s*)?ADD\s*:\s*(.+?)\s*$", re.I)
_NOOP_RE = re.compile(r"^\s*(?:[-*]\s*)?NOOP\b", re.I)
_OBS_RE = re.compile(r"OBSOLETE\s*\[?(\d+)\]?", re.I)


# ---------------------------------------------------------------- 解析
def parse_facts(text: str, cap: int = 6) -> list[str]:
    t = (text or "").strip()
    if t.upper().startswith("NONE"):
        return []
    if "{" in t and '"facts"' in t:                                  # 容忍模型输出 Mem0 原版的 JSON 格式
        try:
            obj = json.loads(t[t.find("{"): t.rfind("}") + 1])
            return [str(f).strip() for f in obj.get("facts", []) if str(f).strip()][:cap]
        except json.JSONDecodeError:
            pass
    out = []
    for line in t.splitlines():
        m = _FACT_RE.match(line)
        if m and len(m.group(1)) >= 6:
            out.append(m.group(1))
    return out[:cap]


def parse_update(text: str) -> list[tuple[str, int | None, str]]:
    ops: list[tuple[str, int | None, str]] = []
    for line in (text or "").splitlines():
        if m := _UPD_RE.match(line):
            ops.append(("UPDATE", int(m.group(1)), m.group(2)))
        elif m := _DEL_RE.match(line):
            ops.append(("DELETE", int(m.group(1)), ""))
        elif m := _ADD_RE.match(line):
            ops.append(("ADD", None, m.group(1)))
        elif _NOOP_RE.match(line):
            ops.append(("NOOP", None, ""))
    return ops


def norm_ent(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split())


def parse_triplets(text: str, owner: str | None, cap: int = 8) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for line in (text or "").splitlines():
        parts = [p.strip(" -*<>\"'") for p in line.split("|")]
        if len(parts) != 3 or not all(parts):
            continue
        s, r, o = parts
        if owner and norm_ent(s) in ("i", "me", "user", "speaker"):
            s = owner
        r = re.sub(r"[^a-z0-9]+", "_", r.lower()).strip("_")
        if r and len(s) <= 60 and len(o) <= 80 and (s, r, o) not in out:
            out.append((s, r, o))
    return out[:cap]


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(arr.astype(np.float16).tobytes()).decode("ascii")


def _dec(data: str, shape) -> np.ndarray:
    emb = np.frombuffer(base64.b64decode(data), dtype=np.float16).reshape(tuple(shape)).astype(np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12) if emb.size else emb


# ---------------------------------------------------------------- 记忆库
class _Bank:
    """一位说话人（或共享）的记忆库：向量记忆 + 可选的图三元组。"""

    def __init__(self) -> None:
        self.mem: dict[int, dict] = {}
        self.emb: dict[int, np.ndarray] = {}
        self.next = 0
        self.triplets: list[dict] = []
        self.t_emb: dict[int, np.ndarray] = {}
        self.t_next = 0

    def similar(self, vec: np.ndarray, k: int) -> list[tuple[float, int]]:
        ids = list(self.mem)
        if not ids:
            return []
        sims = np.array([float(vec @ self.emb[i]) for i in ids])
        return [(float(sims[j]), ids[j]) for j in np.argsort(-sims, kind="stable")[:k]]


class Mem0Store(BaseMemoryStore):
    """llm 需有 chat(messages)->dict（建议 num_predict≈256）；embedder 需有 model 属性和 embed(texts, is_query)。

    建库参数（改动会换缓存目录）：m、s、summary_every、per_speaker、resolve_dates、graph。
    查询期参数：top_k_mem（每个库取多少条记忆）、graph_top、order（score|time）、show_refs、use_graph。
    retrieve 忽略传入的 top_k，条数由 top_k_mem 决定。
    建库的 LLM 调用有缓存：先跑 mem0 再跑 mem0g，向量记忆部分的调用会命中缓存，只有图部分是新调用。
    """

    def __init__(self, cache_root: str | Path, *, llm, embedder, m: int = 10, s: int = 10, summary_every: int = 10,
                 per_speaker: bool = True, resolve_dates: bool = False, graph: bool = False,
                 top_k_mem: int = 10, graph_top: int = 15, order: str = "score", show_refs: bool = True,
                 use_graph: bool = True) -> None:
        llm_tag = re.sub(r"[^\w.-]", "-", str(getattr(llm, "model", "llm")))
        emb_tag = re.sub(r"[^\w.-]", "-", embedder.model)
        super().__init__(cache_root, config_tag=(f"mem0_{llm_tag}_{emb_tag}_m{m}_s{s}_se{summary_every}_ps{int(per_speaker)}"
                                                 f"_rd{int(resolve_dates)}_g{int(graph)}_{PROMPT_VERSION}"))
        self.llm, self.embedder = llm, embedder
        self.m, self.s, self.summary_every = m, s, summary_every
        self.per_speaker, self.resolve_dates, self.graph = per_speaker, resolve_dates, graph
        self.top_k_mem, self.graph_top, self.order, self.show_refs, self.use_graph = top_k_mem, graph_top, order, show_refs, use_graph
        self._reset()

    def _reset(self) -> None:
        self.banks: dict[str, _Bank] = {}
        self.summary = ""
        self.stats: Counter = Counter()

    def _ask(self, system: str, user: str) -> str:
        self.stats["llm_calls"] += 1
        return self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])["content"].strip()

    # ------------------------------------------------------------ 建库
    @staticmethod
    def _make_pairs(turns: list[Turn]) -> list[list[Turn]]:
        pairs: list[list[Turn]] = []
        i = 0
        while i < len(turns):
            j = i
            while j < len(turns) and turns[j].session_id == turns[i].session_id:
                j += 1
            pairs.extend(turns[a: min(a + 2, j)] for a in range(i, j, 2))
            i = j
        return pairs

    @staticmethod
    def _line(t: Turn) -> str:
        return f"[{t.dia_id}] {t.speaker}: {t.text}"

    def _extract(self, owner: str | None, pair: list[Turn], history: list[Turn]) -> list[str]:
        if owner:
            system = EXTRACT_SYSTEM.format(about=f"about {owner}", naming=f"Use {owner}'s name (never 'I').",
                                           scope=f"Extract facts ONLY from {owner}'s own messages in the latest pair; the other person's messages are context.")
        else:
            system = EXTRACT_SYSTEM.format(about="about the two speakers", naming="Use each person's name (never 'I').",
                                           scope="Extract facts from both speakers' messages in the latest pair.")
        user = (f"Conversation summary so far:\n{self.summary or '(none)'}\n\n"
                f"Recent messages (context only):\n{chr(10).join(self._line(t) for t in history) or '(none)'}\n\n"
                f"Latest message pair (session date: {pair[0].timestamp or 'unknown'}):\n{chr(10).join(self._line(t) for t in pair)}\n\nFacts:")
        return parse_facts(self._ask(system, user))

    def _store_memory(self, bank: _Bank, text: str, date_str: str, refs: list[str], vec: np.ndarray) -> None:
        i, bank.next = bank.next, bank.next + 1
        bank.mem[i] = {"id": i, "text": text, "date": date_str, "updated": date_str, "refs": list(refs)}
        bank.emb[i] = vec

    def _update(self, bank: _Bank, facts: list[str], pair: list[Turn], date_str: str, base) -> None:
        refs = [t.dia_id for t in pair if t.dia_id]
        fvecs = self.embedder.embed(facts)
        cand: dict[int, dict] = {}
        for v in fvecs:
            for _, i in bank.similar(v, self.s):
                cand[i] = bank.mem[i]
        cand_ids = sorted(cand)
        ops: list[tuple[str, int | None, str]] = []
        if cand_ids:
            user = ("Existing memories:\n" + "\n".join(f"[{k}] {cand[i]['text']}" for k, i in enumerate(cand_ids))
                    + "\n\nNew candidate facts:\n" + "\n".join(f"{n + 1}. {f}" for n, f in enumerate(facts)) + "\n\nOperations:")
            ops = parse_update(self._ask(UPDATE_SYSTEM, user))
            if not ops:
                self.stats["fallback_add"] += 1
        else:
            self.stats["direct_add"] += 1
        if not ops:                                                   # 无相似记忆，或输出无法解析：全部 ADD
            ops = [("ADD", None, f) for f in facts]
        texts: list[str] = []
        todo: list[tuple[str, int | None, str]] = []
        for kind, k, text in ops:
            if kind in ("UPDATE", "DELETE") and (k is None or not 0 <= k < len(cand_ids)):
                self.stats["bad_ref"] += 1
                continue
            if kind in ("ADD", "UPDATE"):
                text = " ".join(text.split())
                if len(text) < 6:
                    self.stats["bad_op"] += 1
                    continue
                if self.resolve_dates:
                    text = annotate_dates(text, base)
                texts.append(text)
            todo.append((kind, k, text))
        vecs = iter(self.embedder.embed(texts)) if texts else iter(())
        for kind, k, text in todo:
            if kind == "ADD":
                self._store_memory(bank, text, date_str, refs, next(vecs))
                self.stats["add"] += 1
            elif kind == "UPDATE":
                i = cand_ids[k]
                if i in bank.mem:
                    bank.mem[i].update(text=text, updated=date_str, refs=list(dict.fromkeys(bank.mem[i]["refs"] + refs)))
                    bank.emb[i] = next(vecs)
                    self.stats["update"] += 1
            elif kind == "DELETE":
                i = cand_ids[k]
                if bank.mem.pop(i, None) is not None:
                    bank.emb.pop(i, None)
                    self.stats["delete"] += 1
            else:
                self.stats["noop"] += 1

    # ------------------------------------------------------------ 图（Mem0g）
    def _graph_step(self, bank: _Bank, owner: str | None, pair: list[Turn], date_str: str) -> None:
        if owner:
            system = TRIPLET_SYSTEM.format(about=f"about {owner}", naming=f"use {owner} for 'I'",
                                           scope=f"Only use {owner}'s own messages in the latest pair; the other person's messages are context.")
        else:
            system = TRIPLET_SYSTEM.format(about="about the two speakers", naming="use each speaker's name for 'I'",
                                           scope="Use both speakers' messages.")
        user = f"Latest message pair (session date: {pair[0].timestamp or 'unknown'}):\n" + "\n".join(self._line(t) for t in pair) + "\n\nTriplets:"
        trips = parse_triplets(self._ask(system, user), owner)
        if not trips:
            return
        sources = {norm_ent(s) for s, _, _ in trips}
        cand = [t for t in bank.triplets if t["valid"] and norm_ent(t["s"]) in sources][-15:]
        if cand:                                                      # 冲突检测 + 更新解析：被取代的旧关系标记失效
            user2 = ("Existing relations:\n" + "\n".join(f"[{k}] {t['s']} | {t['r']} | {t['o']}" for k, t in enumerate(cand))
                     + "\n\nNew relations:\n" + "\n".join(f"{s} | {r} | {o}" for s, r, o in trips) + "\n\nObsolete:")
            for k in {int(x) for x in _OBS_RE.findall(self._ask(CONFLICT_SYSTEM, user2))}:
                if 0 <= k < len(cand) and cand[k]["valid"]:
                    cand[k]["valid"] = False
                    self.stats["obsolete"] += 1
        have = {(norm_ent(t["s"]), t["r"], norm_ent(t["o"])) for t in bank.triplets if t["valid"]}
        fresh = []
        for s, r, o in trips:
            key = (norm_ent(s), r, norm_ent(o))
            if key not in have:
                have.add(key)
                fresh.append((s, r, o))
        if not fresh:
            return
        refs = [t.dia_id for t in pair if t.dia_id]
        vecs = self.embedder.embed([f"{s} {r.replace('_', ' ')} {o}" for s, r, o in fresh])
        for (s, r, o), v in zip(fresh, vecs):
            tid, bank.t_next = bank.t_next, bank.t_next + 1
            bank.triplets.append({"id": tid, "s": s, "r": r, "o": o, "date": date_str, "refs": refs, "valid": True})
            bank.t_emb[tid] = v
            self.stats["triplets"] += 1

    # ------------------------------------------------------------ 主流程
    def _process(self, bank: _Bank, owner: str | None, pair: list[Turn], history: list[Turn]) -> None:
        d = parse_session_date(pair[0].timestamp)
        date_str = fmt_date(d) if d else pair[0].timestamp
        facts = self._extract(owner, pair, history)
        self.stats["facts"] += len(facts)
        if facts:
            self._update(bank, facts, pair, date_str, d)
        if self.graph:
            self._graph_step(bank, owner, pair, date_str)

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self._reset()
        speakers = list(dict.fromkeys(t.speaker for t in turns))[:2]
        keys = speakers if self.per_speaker else ["all"]
        self.banks = {k: _Bank() for k in keys}
        history: deque[Turn] = deque(maxlen=self.m)
        pairs = self._make_pairs(turns)
        it = tqdm(pairs, desc=f"mem0[{conv_id}]", unit="pair") if tqdm is not None else pairs
        recent: list[Turn] = []
        for n, pair in enumerate(it, start=1):
            for key, bank in self.banks.items():
                owner = key if self.per_speaker else None
                if owner and not any(t.speaker == owner for t in pair):
                    continue
                self._process(bank, owner, pair, list(history))
            history.extend(pair)
            recent.extend(pair)
            if n % self.summary_every == 0:                          # 异步摘要模块：定期刷新，之后的抽取使用新摘要
                self.summary = " ".join(self._ask(SUMMARY_SYSTEM, f"Current summary: {self.summary or '(none)'}\n\nNew messages:\n"
                                                  + "\n".join(f"{t.speaker}: {t.text}" for t in recent)).split())
                recent = []
                self.stats["summaries"] += 1
        self.stats["memories"] = sum(len(b.mem) for b in self.banks.values())
        if self.graph:
            self.stats["valid_triplets"] = sum(t["valid"] for b in self.banks.values() for t in b.triplets)
        logger.info("[%s] Mem0 建库完成：%s", conv_id, dict(self.stats))

    # ------------------------------------------------------------ 缓存
    def _dump_state(self) -> dict:
        banks = {}
        for key, b in self.banks.items():
            ids = list(b.mem)
            tids = [t["id"] for t in b.triplets]
            m_arr = np.stack([b.emb[i] for i in ids]) if ids else np.zeros((0, 0), np.float32)
            t_arr = np.stack([b.t_emb[i] for i in tids]) if tids else np.zeros((0, 0), np.float32)
            banks[key] = {"mem": [b.mem[i] for i in ids], "next": b.next, "m_shape": list(m_arr.shape), "m_b64": _enc(m_arr),
                          "triplets": b.triplets, "t_next": b.t_next, "t_shape": list(t_arr.shape), "t_b64": _enc(t_arr)}
        return {"banks": banks, "summary": self.summary, "stats": dict(self.stats)}

    def _load_state(self, state: dict) -> None:
        self._reset()
        self.summary, self.stats = state["summary"], Counter(state.get("stats", {}))
        for key, d in state["banks"].items():
            b = _Bank()
            m_arr, t_arr = _dec(d["m_b64"], d["m_shape"]), _dec(d["t_b64"], d["t_shape"])
            b.mem = {m["id"]: m for m in d["mem"]}
            b.emb = {m["id"]: m_arr[k] for k, m in enumerate(d["mem"])}
            b.next, b.t_next = d["next"], d["t_next"]
            b.triplets = d["triplets"]
            b.t_emb = {t["id"]: t_arr[k] for k, t in enumerate(b.triplets)}
            self.banks[key] = b

    # ------------------------------------------------------------ 检索
    def _graph_lines(self, bank: _Bank, qv: np.ndarray, query: str) -> list[str]:
        valid = [t for t in bank.triplets if t["valid"]]
        if not valid:
            return []
        qn = " " + norm_ent(query) + " "
        sims = {t["id"]: float(qv @ bank.t_emb[t["id"]]) for t in valid}
        entity_hits = {t["id"] for t in valid if f" {norm_ent(t['s'])} " in qn or f" {norm_ent(t['o'])} " in qn}   # 实体为中心
        semantic = sorted(sims, key=lambda i: -sims[i])[: self.graph_top]                                          # 语义三元组
        chosen = sorted(entity_hits | set(semantic), key=lambda i: (-sims[i], i))[: self.graph_top]
        by_id = {t["id"]: t for t in valid}
        if self.order == "time":
            chosen.sort()
        return [f"- {by_id[i]['s']} -[{by_id[i]['r']}]-> {by_id[i]['o']} ({by_id[i]['date']})" for i in chosen]

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        if not self.banks:
            return []
        qv = self.embedder.embed([query], is_query=True)[0]
        out: list[str] = []
        for key, bank in self.banks.items():
            if bank.mem:
                ranked = bank.similar(qv, self.top_k_mem)
                ids = [i for _, i in ranked]
                if self.order == "time":
                    ids.sort()
                lines = []
                for i in ids:
                    mm = bank.mem[i]
                    ref = f" (ref: {','.join(mm['refs'])})" if self.show_refs and mm["refs"] else ""
                    lines.append(f"- [{mm['date']}] {mm['text']}{ref}")
                out.append((f"Memories for {key}:\n" if self.per_speaker else "Memories:\n") + "\n".join(lines))
            if self.graph and self.use_graph:
                gl = self._graph_lines(bank, qv, query)
                if gl:
                    out.append((f"Relations for {key}:\n" if self.per_speaker else "Relations:\n") + "\n".join(gl))
        return out
