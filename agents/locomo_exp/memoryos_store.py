"""MemoryOS（Memory OS of AI Agent, EMNLP 2025）的复现实现，接入本项目的 store 接口，用于 LoCoMo 评测。

架构（按论文）：
  STM  短期记忆：固定长度（7）的对话页队列；队列满时最旧的页按 FIFO 迁入 MTM。
  MTM  中期记忆：分段-分页。页并入相似度 Fscore = cos(e_s, e_p) + Jaccard(K_s, K_p) > θ(0.6) 的段，
       否则新建段；段内容由 LLM 摘要。段的热度 Heat = α·N_visit + β·L_interaction + γ·exp(-Δt/μ)；
       超过容量（200 段）时淘汰热度最低的段。
  LPM  长期个人记忆：热度超过 τ(5) 的段触发 LLM 抽取，写入每位说话人的知识库（FIFO 100）与特质，
       迁移后该段的 L_interaction 清零。
  检索：STM 全取；MTM 两阶段——先按 Fscore 取 top-m(5) 段，再在这些段的页里按语义相似度取 top-k(10) 页；
       LPM 取每位说话人知识库中最相关的 10 条，加上全部特质。

与论文/官方实现的差异（均为适配 LoCoMo 与本地小模型所做的取舍）：
  - LoCoMo 没有 user/assistant：把会话内相邻两轮配成一页（Q=前一轮，R=后一轮），两位说话人对称地各有一份知识库/特质。
  - 论文的 90 维用户特质体系未复现，改为由 LLM 增量维护的自由文本特质列表。
  - 段关键词 K_s 取其所有页关键词的并集（论文由 LLM 汇总），以减少 LLM 调用。
  - "对话链"（每页 2 次 LLM 调用）默认关闭，use_chain=True 开启；论文消融里它影响最小。
  - 时间用对话自身的时间戳（秒）代替墙钟，使热度的时间衰减对离线回放有意义。
  - 检索默认不改动热度（update_on_retrieve=False），保证各问题之间互不影响。
"""
from __future__ import annotations

import base64
import logging
import re
from collections import Counter, deque
from pathlib import Path

import numpy as np

from retrieval import tokenize
from schemas import Turn
from stores import BaseMemoryStore
from timeutil import fmt_date, parse_session_date

try:
    from tqdm import tqdm
except ImportError:  # 没装 tqdm 时退化为普通迭代
    tqdm = None  # type: ignore[assignment]

logger = logging.getLogger("locomo_exp")

PROMPT_VERSION = "v1"

KEYWORD_SYSTEM = ("Extract up to {n} keywords (names, places, objects, activities, topics) from the text. "
                  "Output a comma-separated list only.")
SUMMARY_SYSTEM = ("You summarize a group of related dialogue pages into 2-3 sentences. Keep names, places, dates "
                  "and key details. If a current summary is given, update it with the new page. Output the summary only.")
CHAIN_REL_SYSTEM = ("Decide whether the new dialogue page continues the same conversation thread as the previous one. "
                    "Answer with one word: yes or no.")
CHAIN_SUM_SYSTEM = "Summarize this chain of consecutive dialogue pages in at most 2 sentences. Output the summary only."
LPM_SYSTEM = """You maintain persona memory for two people in a long conversation: {a} and {b}.
From the dialogue pages, extract lines in exactly this format:
FACT <name>: <one short, self-contained fact about that person; keep the date if the dialogue gives one>
TRAIT <name>: <one short stable trait, interest, habit or preference of that person>
Only use what is stated. At most 6 FACT and 3 TRAIT lines per person. Output the lines only."""

_STOP = set("""the and for that this with you your have has was were are but not its just what about from they them their
there would could should been will how did does do is it in on at to of a an i me my we our so if or as be by he she his
her him get got like really very also can all out up one some more when who which than then too yeah oh wow hey hi thanks
thank good great lot much way time""".split())
_LPM_RE = re.compile(r"^\s*(?:[-*]\s*)?(FACT|TRAIT)\s*[<\[]?([^:<>\]]+?)[>\]]?\s*:\s*(.+?)\s*$", re.I)


# ---------------------------------------------------------------- 小工具
def rule_keywords(text: str, n: int = 8) -> list[str]:
    toks = [t for t in tokenize(text) if len(t) >= 3 and t not in _STOP and not t.isdigit()]
    return [w for w, _ in Counter(toks).most_common()][:n] if toks else []


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def session_seconds(ts: str, fallback: float) -> float:
    """'1:56 pm on 8 May, 2023' → 秒（仅用于热度衰减，只要单调且量纲合理即可）。"""
    d = parse_session_date(ts)
    if d is None:
        return fallback
    sec = d.toordinal() * 86400.0
    m = re.search(r"(\d{1,2}):(\d{2})\s*([ap]m)?", ts, re.I)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
        if ap:
            h = h % 12 + (12 if ap == "pm" else 0)
        sec += h * 3600 + mi * 60
    return sec


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(arr.astype(np.float16).tobytes()).decode("ascii")


def _dec(data: str, shape) -> np.ndarray:
    emb = np.frombuffer(base64.b64decode(data), dtype=np.float16).reshape(tuple(shape)).astype(np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12) if emb.size else emb


class MemoryOSConfig:
    """影响建库的参数（改动会换缓存目录）。"""

    def __init__(self, stm_capacity: int = 7, mtm_capacity: int = 200, theta: float = 0.6, tau: float = 5.0,
                 alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, mu: float = 1e7,
                 kb_capacity: int = 100, use_chain: bool = False, max_keywords: int = 8, lpm_pages: int = 12) -> None:
        self.stm_capacity, self.mtm_capacity, self.theta, self.tau = stm_capacity, mtm_capacity, theta, tau
        self.alpha, self.beta, self.gamma, self.mu = alpha, beta, gamma, mu
        self.kb_capacity, self.use_chain, self.max_keywords, self.lpm_pages = kb_capacity, use_chain, max_keywords, lpm_pages

    def tag(self) -> str:
        return (f"stm{self.stm_capacity}_mtm{self.mtm_capacity}_th{self.theta}_tau{self.tau}_a{self.alpha}b{self.beta}"
                f"g{self.gamma}_mu{self.mu:g}_kb{self.kb_capacity}_ch{int(self.use_chain)}_kw{self.max_keywords}_lp{self.lpm_pages}")


# ---------------------------------------------------------------- MemoryOS
class MemoryOSStore(BaseMemoryStore):
    """llm 需有 chat(messages)->dict（建议 num_predict≈200）；embedder 需有 model 属性和 embed(texts, is_query)。

    查询期参数（可随时修改，无需重建）：top_m、top_k、kb_top、use_stm / use_mtm / use_lpm（对应论文消融）、
    order（score=按相似度，time=按时间）、query_keywords（llm|rule）、update_on_retrieve、show_chain_meta。
    retrieve 忽略传入的 top_k，页数由 self.top_k（默认 10，论文在 LoCoMo 上的设置）决定。
    """

    def __init__(self, cache_root: str | Path, *, llm, embedder, cfg: MemoryOSConfig | None = None,
                 top_m: int = 5, top_k: int = 10, kb_top: int = 10, use_stm: bool = True, use_mtm: bool = True,
                 use_lpm: bool = True, order: str = "score", query_keywords: str = "llm",
                 update_on_retrieve: bool = False, show_chain_meta: bool = False) -> None:
        self.cfg = cfg or MemoryOSConfig()
        llm_tag = re.sub(r"[^\w.-]", "-", str(getattr(llm, "model", "llm"))) if llm is not None else "nollm"
        emb_tag = re.sub(r"[^\w.-]", "-", embedder.model)
        super().__init__(cache_root, config_tag=f"memoryos_{llm_tag}_{emb_tag}_{self.cfg.tag()}_{PROMPT_VERSION}")
        self.llm, self.embedder = llm, embedder
        self.top_m, self.top_k, self.kb_top = top_m, top_k, kb_top
        self.use_stm, self.use_mtm, self.use_lpm = use_stm, use_mtm, use_lpm
        self.order, self.query_keywords, self.update_on_retrieve = order, query_keywords, update_on_retrieve
        self.show_chain_meta = show_chain_meta
        self._reset()

    def _reset(self) -> None:
        self.speakers: list[str] = []
        self.pages: list[dict] = []
        self.page_emb = np.zeros((0, 0), dtype=np.float32)
        self.stm: list[int] = []
        self.segments: list[dict] = []
        self.seg_emb: dict[int, np.ndarray] = {}
        self._next_seg = 0
        self.kb: dict[str, list[dict]] = {}
        self.kb_emb: dict[str, list[np.ndarray]] = {}
        self.traits: dict[str, list[str]] = {}
        self.now = 0.0
        self.stats: Counter = Counter()
        self._qk_cache: dict[str, list[str]] = {}

    # ------------------------------------------------------------ LLM 辅助
    def _ask(self, system: str, user: str) -> str:
        self.stats["llm_calls"] += 1
        return self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])["content"].strip()

    def _keywords(self, text: str) -> list[str]:
        n = self.cfg.max_keywords
        if self.llm is not None:
            out = self._ask(KEYWORD_SYSTEM.format(n=n), text)
            kws = [k.strip(" -*.\"'").lower() for k in re.split(r"[,\n;]", out) if k.strip(" -*.\"'")]
            kws = [k for k in kws if 0 < len(k) <= 40][:n]
            if kws:
                return kws
            self.stats["keyword_fallback"] += 1
        return rule_keywords(text, n)

    @staticmethod
    def _page_text(p: dict) -> str:
        return "\n".join(f"{t['speaker']}: {t['text']}" for t in p["turns"])

    def _page_line(self, p: dict) -> str:
        d = parse_session_date(p["timestamp"])
        body = " | ".join(f"[{i}] {t['speaker']}: {t['text']}" for i, t in zip(p["dia_ids"], p["turns"]))
        return f"[{fmt_date(d) if d else p['timestamp']}] {body}"

    # ------------------------------------------------------------ 建库：页 → STM → MTM → LPM
    def _make_pages(self, turns: list[Turn]) -> list[dict]:
        pages: list[dict] = []
        i = 0
        while i < len(turns):
            j = i
            while j < len(turns) and turns[j].session_id == turns[i].session_id:
                j += 1
            base = session_seconds(turns[i].timestamp, float(len(pages)) * 3600.0)
            for k, a in enumerate(range(i, j, 2)):              # 相邻两轮配成一页
                grp = turns[a: min(a + 2, j)]
                pages.append({"idx": len(pages), "dia_ids": [t.dia_id for t in grp], "timestamp": grp[0].timestamp,
                              "turns": [{"speaker": t.speaker, "text": t.text} for t in grp],
                              "t": base + k, "keywords": [], "meta": "", "chain": [len(pages)]})
            i = j
        return pages

    def _chain_step(self, p: dict) -> None:
        prev = self.pages[p["idx"] - 1] if p["idx"] > 0 else None
        related = False
        if prev is not None:
            ctx = prev["meta"] or self._page_text(prev)
            related = self._ask(CHAIN_REL_SYSTEM, f"Previous page (or chain summary):\n{ctx}\n\nNew page:\n{self._page_text(p)}"
                                ).lower().startswith("yes")
        p["chain"] = ((prev["chain"] if related else []) + [p["idx"]])[-4:]
        p["meta"] = self._ask(CHAIN_SUM_SYSTEM, "\n\n".join(self._page_text(self.pages[i]) for i in p["chain"]))
        self.stats["chain_related"] += int(related)

    def _summarize(self, old: str, page: dict) -> str:
        d = parse_session_date(page["timestamp"])
        user = (f"Current summary: {old}\n\n" if old else "") + f"New dialogue page ({fmt_date(d) if d else page['timestamp']}):\n{self._page_text(page)}"
        out = " ".join(self._ask(SUMMARY_SYSTEM, user).split()) if self.llm is not None else ""
        return out or (old + " " + self._page_text(page).replace("\n", " "))[:400].strip()

    def _heat(self, seg: dict) -> float:
        c = self.cfg
        rec = float(np.exp(-max(0.0, self.now - seg["last_access"]) / c.mu))
        return c.alpha * seg["n_visit"] + c.beta * seg["l_inter"] + c.gamma * rec

    def _to_mtm(self, idx: int) -> None:
        page = self.pages[idx]
        page["keywords"] = self._keywords(self._page_text(page))
        pe, pk = self.page_emb[idx], set(page["keywords"])
        best, best_score = None, -1.0
        for seg in self.segments:
            score = float(pe @ self.seg_emb[seg["id"]]) + jaccard(pk, set(seg["keywords"]))
            if score > best_score:
                best, best_score = seg, score
        if best is not None and best_score > self.cfg.theta:
            best["pages"].append(idx)
            best["l_inter"] += 1
            best["keywords"] = list(dict.fromkeys(best["keywords"] + page["keywords"]))
            best["summary"] = self._summarize(best["summary"], page)
            self.seg_emb[best["id"]] = self.embedder.embed([best["summary"]])[0]
            self.stats["merged"] += 1
        else:
            seg = {"id": self._next_seg, "pages": [idx], "summary": self._summarize("", page), "keywords": list(page["keywords"]),
                   "n_visit": 0, "l_inter": 1, "last_access": self.now}
            self._next_seg += 1
            self.segments.append(seg)
            self.seg_emb[seg["id"]] = self.embedder.embed([seg["summary"]])[0]
            self.stats["new_segments"] += 1

    def _add_facts(self, speaker: str, facts: list[str], date_str: str) -> None:
        if not facts:
            return
        vecs = self.embedder.embed(facts)
        for f, v in zip(facts, vecs):
            self.kb[speaker].append({"text": f, "date": date_str})
            self.kb_emb[speaker].append(v)
        while len(self.kb[speaker]) > self.cfg.kb_capacity:      # FIFO
            self.kb[speaker].pop(0)
            self.kb_emb[speaker].pop(0)

    def _promote(self, seg: dict) -> None:
        pages = [self.pages[i] for i in seg["pages"][-self.cfg.lpm_pages:]]
        if self.llm is not None and len(self.speakers) == 2:
            a, b = self.speakers
            out = self._ask(LPM_SYSTEM.format(a=a, b=b), "\n".join(self._page_line(p) for p in pages))
            d = parse_session_date(pages[-1]["timestamp"])
            date_str = fmt_date(d) if d else pages[-1]["timestamp"]
            facts: dict[str, list[str]] = {a: [], b: []}
            for line in out.splitlines():
                m = _LPM_RE.match(line)
                if not m:
                    continue
                name = next((s for s in self.speakers if s.lower() in m.group(2).lower().strip() or m.group(2).lower().strip() in s.lower()), None)
                if name is None:
                    continue
                if m.group(1).upper() == "FACT":
                    facts[name].append(f"[{date_str}] {m.group(3)}")
                elif m.group(3) not in self.traits[name]:
                    self.traits[name] = (self.traits[name] + [m.group(3)])[-30:]
            for sp in self.speakers:
                self._add_facts(sp, facts[sp], date_str)
        seg["l_inter"] = 0                                     # 迁移后页数清零，热度回落
        self.stats["promotions"] += 1

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self._reset()
        self.speakers = list(dict.fromkeys(t.speaker for t in turns))[:2]
        for sp in self.speakers:
            self.kb[sp], self.kb_emb[sp], self.traits[sp] = [], [], []
        self.pages = self._make_pages(turns)
        self.page_emb = self.embedder.embed([self._page_text(p) for p in self.pages]) if self.pages else np.zeros((0, 0), np.float32)
        stm: deque[int] = deque()
        it = tqdm(self.pages, desc=f"memoryos[{conv_id}]", unit="page") if tqdm is not None else self.pages
        for p in it:
            self.now = p["t"]
            if self.cfg.use_chain and self.llm is not None:
                self._chain_step(p)
            stm.append(p["idx"])
            while len(stm) > self.cfg.stm_capacity:           # STM → MTM（FIFO）
                self._to_mtm(stm.popleft())
                for seg in list(self.segments):               # MTM → LPM
                    if self._heat(seg) > self.cfg.tau:
                        self._promote(seg)
                while len(self.segments) > self.cfg.mtm_capacity:   # 淘汰热度最低的段
                    victim = min(self.segments, key=lambda s: (self._heat(s), s["id"]))
                    self.segments.remove(victim)
                    self.seg_emb.pop(victim["id"], None)
                    self.stats["evicted"] += 1
        self.stm = list(stm)
        self.stats.update(pages=len(self.pages), segments=len(self.segments),
                          kb_entries=sum(len(v) for v in self.kb.values()))
        logger.info("[%s] MemoryOS 建库完成：%s", conv_id, dict(self.stats))

    # ------------------------------------------------------------ 缓存
    def _dump_state(self) -> dict:
        ids = [s["id"] for s in self.segments]
        seg_arr = np.stack([self.seg_emb[i] for i in ids]) if ids else np.zeros((0, 0), np.float32)
        kb_arr = {sp: (np.stack(v) if v else np.zeros((0, 0), np.float32)) for sp, v in self.kb_emb.items()}
        return {
            "speakers": self.speakers, "now": self.now, "pages": self.pages, "stm": self.stm,
            "segments": self.segments, "next_seg": self._next_seg,
            "page_shape": list(self.page_emb.shape), "page_b64": _enc(self.page_emb),
            "seg_shape": list(seg_arr.shape), "seg_b64": _enc(seg_arr),
            "kb": self.kb, "kb_shapes": {sp: list(a.shape) for sp, a in kb_arr.items()},
            "kb_b64": {sp: _enc(a) for sp, a in kb_arr.items()}, "traits": self.traits, "stats": dict(self.stats),
        }

    def _load_state(self, state: dict) -> None:
        self._reset()
        self.speakers, self.now, self.pages, self.stm = state["speakers"], state["now"], state["pages"], state["stm"]
        self.segments, self._next_seg = state["segments"], state["next_seg"]
        self.page_emb = _dec(state["page_b64"], state["page_shape"])
        seg_arr = _dec(state["seg_b64"], state["seg_shape"])
        self.seg_emb = {s["id"]: seg_arr[i] for i, s in enumerate(self.segments)}
        self.kb, self.traits = state["kb"], state["traits"]
        self.kb_emb = {sp: list(_dec(state["kb_b64"][sp], state["kb_shapes"][sp])) for sp in self.kb}
        self.stats = Counter(state.get("stats", {}))

    # ------------------------------------------------------------ 检索
    def _qkw(self, query: str) -> list[str]:
        if query not in self._qk_cache:
            if self.query_keywords == "llm" and self.llm is not None:
                out = self._ask(KEYWORD_SYSTEM.format(n=self.cfg.max_keywords), query)
                kws = [k.strip(" -*.\"'").lower() for k in re.split(r"[,\n;]", out) if k.strip(" -*.\"'")][: self.cfg.max_keywords]
                self._qk_cache[query] = kws or rule_keywords(query, self.cfg.max_keywords)
            else:
                self._qk_cache[query] = rule_keywords(query, self.cfg.max_keywords)
        return self._qk_cache[query]

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        if not self.pages:
            return []
        out: list[str] = []
        qv = self.embedder.embed([query], is_query=True)[0]
        if self.use_stm and self.stm:
            out.append("Recent conversation (short-term memory):\n" + "\n".join(self._page_line(self.pages[i]) for i in self.stm))
        if self.use_mtm and self.segments:
            kq = set(self._qkw(query))
            scored = sorted(((float(qv @ self.seg_emb[s["id"]]) + jaccard(kq, set(s["keywords"])), s["id"], s) for s in self.segments),
                            key=lambda x: (-x[0], x[1]))[: self.top_m]
            cand = [i for _, _, s in scored for i in s["pages"]]
            ranked = sorted(cand, key=lambda i: (-float(qv @ self.page_emb[i]), i))[: self.top_k]
            if self.order == "time":
                ranked.sort()
            if self.update_on_retrieve:
                for _, _, s in scored:
                    s["n_visit"] += 1
                    s["last_access"] = self.now
            if ranked:
                lines = []
                for i in ranked:
                    lines.append(self._page_line(self.pages[i]))
                    if self.show_chain_meta and self.pages[i]["meta"]:
                        lines.append(f"    (chain summary: {self.pages[i]['meta']})")
                out.append("Retrieved memory pages (mid-term memory):\n" + "\n".join(lines))
        if self.use_lpm:
            lines = []
            for sp in self.speakers:
                if self.kb.get(sp):
                    sims = np.array([float(qv @ v) for v in self.kb_emb[sp]])
                    for j in sorted(np.argsort(-sims, kind="stable")[: self.kb_top]):     # 取最相关的，再按写入先后排列
                        lines.append(f"- {sp}: {self.kb[sp][j]['text']}")
                if self.traits.get(sp):
                    lines.append(f"- {sp}'s traits: " + "; ".join(self.traits[sp]))
            if lines:
                out.append("Persona knowledge (long-term memory):\n" + "\n".join(lines))
        return out
