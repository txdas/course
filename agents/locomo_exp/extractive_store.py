"""抽取式记忆层（Mem0 风格的简化版）。

建库阶段：按会话分窗口，让 LLM 把对话抽成"独立、带人名的事实句"；
          时间短语由 timeutil 按会话日期确定性换算；精确重复的事实合并；
          可选的"覆盖"策略把同一 (主体, 属性) 的旧状态标为 superseded。
查询阶段：对事实做 BM25 + 向量混合检索（可选重排），再补若干原文片段兜底。
"""
from __future__ import annotations

import base64
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np

from retrieval import BM25Index, hybrid_rank
from schemas import FactCard, Turn
from stores import BaseMemoryStore, HybridRAGStore, evidence_ids
from timeutil import fmt_date, parse_session_date, resolve_time

try:
    from tqdm import tqdm
except ImportError:  # 没装 tqdm 时退化为普通迭代
    tqdm = None  # type: ignore[assignment]

logger = logging.getLogger("locomo_exp")

PROMPT_VERSION = "v1"   # 改提示词时同步修改，缓存会自动换目录

# 不用 ["string","null"] 这类联合类型：部分 Ollama 版本把 schema 转语法时不支持，用空串表示"无"
FACT_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "fact": {"type": "string"},
                    "time": {"type": "string"},
                    "attribute": {"type": "string"},
                    "turns": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["subject", "fact", "time", "attribute", "turns"],
            },
        }
    },
    "required": ["facts"],
}
EXTRACT_FORMAT = {"type": "json_schema", "json_schema": {"schema": FACT_SCHEMA}}

EXTRACT_SYSTEM = """You extract facts from a chat between two people to build a long-term memory.

Rules:
1. Each fact is ONE short, self-contained English sentence. Always use the person's name; never "I", "he", "she", "they" or "my". Resolve pronouns with the speaker names.
2. Only use information stated in the lines to extract from. Do not guess or add background knowledge.
3. Keep concrete details: names, places, titles, numbers, activities, plans, preferences, relationships, opinions about specific things, and shared images (captions appear in brackets).
4. "time": if the fact has a time reference (yesterday, last Friday, two weeks ago, in June, 2022, ...), copy the phrase exactly as said. Do NOT convert it to a date. Use "" if there is none.
5. "attribute": only for a lasting state that can change later (lives_in, job, relationship_status, favorite_food, ...) give a short snake_case key. Use "" for events and one-off facts.
6. "turns": the ids of the lines the fact comes from, e.g. ["D1:3"].
7. Skip greetings and small talk. If there is nothing to extract, return {"facts": []}.

Example
Lines:
[D1:5] Priya: Yesterday I joined a pottery class - my sister Anika told me about it!
[D1:6] Marco: Nice! I still work at the bakery downtown.
Output:
{"facts": [{"subject": "Priya", "fact": "Priya joined a pottery class that her sister Anika told her about.", "time": "yesterday", "attribute": "", "turns": ["D1:5"]}, {"subject": "Marco", "fact": "Marco works at a bakery downtown.", "time": "", "attribute": "workplace", "turns": ["D1:6"]}]}"""


def parse_facts(text: str) -> list[dict] | None:
    """宽松解析模型输出；无法解析返回 None（与"解析成功但没有事实"的 [] 区分开）。"""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    cands = [t]
    if "{" in t:
        cands.append(t[t.find("{"): t.rfind("}") + 1])
    if "[" in t:
        cands.append(t[t.find("["): t.rfind("]") + 1])
    obj = None
    for c in cands:
        if not c:
            continue
        try:
            obj = json.loads(c)
            break
        except json.JSONDecodeError:
            continue
    if obj is None:
        return None
    if isinstance(obj, dict):
        obj = obj.get("facts")
    if not isinstance(obj, list):
        return None
    return [x for x in obj if isinstance(x, dict)]


def _norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def _clean_attr(a) -> str:
    a = re.sub(r"[^a-z0-9]+", "_", str(a or "").lower()).strip("_")
    return "" if a in {"", "none", "null", "n_a", "na"} else a


def _when_suffix(expr, base) -> str:
    expr = str(expr or "").strip()
    if not expr or expr.lower() in {"null", "none", "n/a", "unknown", "-"}:
        return ""
    resolved = resolve_time(expr, base)
    return f" (event date: {resolved})" if resolved else f" (time mentioned: {expr})"


class ExtractiveMemoryStore(BaseMemoryStore):
    """policy: keep_all（保留全部事实）| supersede（同一主体+属性的旧状态标为 superseded 并不再检索）。

    policy、mode、reranker、raw_k 等都是查询期参数，改动无需重新抽取。
    retrieve 返回 [事实块] + 若干原文片段；事实数 = top_k * facts_per_k。
    """

    def __init__(
        self,
        cache_root: str | Path,
        *,
        extract_llm,
        embedder,
        window: int = 6,
        context_turns: int = 2,
        policy: str = "keep_all",
        mode: str = "hybrid",
        reranker=None,
        pool: int = 30,
        rrf_k: int = 60,
        facts_per_k: int = 2,
        raw_k: int = 2,
        raw_chunk_size: int = 2,
    ) -> None:
        llm_tag = re.sub(r"[^\w.-]", "-", str(getattr(extract_llm, "model", "llm")))
        emb_tag = re.sub(r"[^\w.-]", "-", embedder.model) if embedder is not None else "none"
        super().__init__(
            cache_root,
            config_tag=f"extractive_{llm_tag}_{emb_tag}_w{window}c{context_turns}_r{raw_chunk_size}_{PROMPT_VERSION}",
        )
        self.llm, self.embedder = extract_llm, embedder
        self.window, self.context_turns = window, context_turns
        self.policy, self.mode, self.reranker = policy, mode, reranker
        self.pool, self.rrf_k = pool, rrf_k
        self.facts_per_k, self.raw_k = facts_per_k, raw_k
        self.raw = (
            HybridRAGStore(Path(cache_root) / "raw_fallback", chunk_size=raw_chunk_size,
                           embedder=embedder, pool=pool)
            if embedder is not None else None
        )
        self.facts: list[FactCard] = []
        self.emb = np.zeros((0, 0), dtype=np.float32)
        self.stats: Counter = Counter()
        self._bm25: BM25Index | None = None
        self._texts: list[str] = []

    # ------------------------------------------------------------------ 抽取
    def _messages(self, window: list[Turn], ctx: list[Turn]) -> list[dict[str, str]]:
        names = sorted({t.speaker for t in window + ctx})
        ctx_lines = "\n".join(f"[{t.dia_id}] {t.speaker}: {t.text}" for t in ctx) or "(none)"
        lines = "\n".join(f"[{t.dia_id}] {t.speaker}: {t.text}" for t in window)
        user = (
            f"Session date: {window[0].timestamp or 'unknown'}\n"
            f"Speakers: {', '.join(names)}\n\n"
            f"Earlier lines (context only, do not extract from them):\n{ctx_lines}\n\n"
            f"Lines to extract from:\n{lines}\n\nReturn JSON."
        )
        return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": user}]

    def _extract(self, window: list[Turn], ctx: list[Turn], base) -> list[dict]:
        self.stats["calls"] += 1
        resp = self.llm.chat(self._messages(window, ctx), response_format=EXTRACT_FORMAT)
        items = parse_facts(resp["content"])
        if items is None:                      # 输出被截断或不是 JSON：拆成两半重试
            self.stats["parse_fail"] += 1
            if len(window) > 1:
                mid = len(window) // 2
                left = self._extract(window[:mid], ctx, base)
                right = self._extract(window[mid:], (ctx + window[:mid])[-self.context_turns:] if self.context_turns else [], base)
                return left + right
            self.stats["dropped_turns"] += 1
            return []

        valid = [t.dia_id for t in window]
        out: list[dict] = []
        for it in items:
            fact = str(it.get("fact", "")).strip()
            if len(fact) < 8:
                continue
            ids = [i for i in evidence_ids([str(x) for x in (it.get("turns") or [])]) if i in valid]
            if not ids:                        # 模型没给出有效引用：退化为整个窗口
                self.stats["no_cite"] += 1
                ids = list(valid)
            out.append({
                "subject": str(it.get("subject", "")).strip() or window[0].speaker,
                "fact": fact,
                "when": _when_suffix(it.get("time"), base),
                "attribute": _clean_attr(it.get("attribute")),
                "ids": ids,
                "timestamp": window[0].timestamp,
            })
        return out

    def extract_only(self, turns: list[Turn]) -> list[dict]:
        """只跑抽取、不入库（用于先抽样检查抽取质量）。"""
        by_session: dict[str, list[Turn]] = {}
        for t in turns:
            by_session.setdefault(t.session_id, []).append(t)
        jobs = []
        for sess in by_session.values():
            base = parse_session_date(sess[0].timestamp)
            for i in range(0, len(sess), self.window):
                ctx = sess[max(0, i - self.context_turns): i] if self.context_turns else []
                jobs.append((sess[i: i + self.window], ctx, base))
        it = tqdm(jobs, desc="extract", unit="win") if tqdm is not None else jobs
        out: list[dict] = []
        for window, ctx, base in it:
            out.extend(self._extract(window, ctx, base))
        return out

    # ------------------------------------------------------------------ 建库
    def _build_cards(self, conv_id: str, raw_facts: list[dict]) -> list[FactCard]:
        cards: list[FactCard] = []
        seen: dict[tuple[str, str], int] = {}
        for f in raw_facts:
            key = (_norm_text(f["fact"]), f["when"])
            if key in seen:                    # NOOP：精确重复，只合并证据
                card = cards[seen[key]]
                merged = list(dict.fromkeys(card.evidence_turn.split(",") + f["ids"]))
                card.evidence_turn = ",".join(merged)
                self.stats["merged_dup"] += 1
                continue
            seen[key] = len(cards)
            cards.append(FactCard(
                fact_id=f"{conv_id}_f{len(cards)}",
                subject=f["subject"],
                attribute=f["attribute"] or "fact",
                value=f["fact"] + f["when"],
                timestamp=f["timestamp"],
                evidence_turn=",".join(f["ids"]),
                status="active",
            ))
        return cards

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self.stats = Counter()
        self.raw._ingest(conv_id, turns)
        self.facts = self._build_cards(conv_id, self.extract_only(turns))
        self.stats["facts"] = len(self.facts)
        self.emb = self.embedder.embed([f.value for f in self.facts])
        self._bm25 = None
        self.apply_policy()
        logger.info("[%s] 抽取完成：%s", conv_id, dict(self.stats))

    def apply_policy(self) -> None:
        """按 policy 重新计算每条事实的 status（可在查询期随时调用）。"""
        for f in self.facts:
            f.status = "active"
        if self.policy != "supersede":
            return
        latest: dict[tuple[str, str], FactCard] = {}
        for f in self.facts:                   # 事实按对话先后排列
            if f.attribute == "fact":
                continue
            key = (f.subject.lower(), f.attribute)
            old = latest.get(key)
            if old is not None and _norm_text(old.value) != _norm_text(f.value):
                old.status = "superseded"
            latest[key] = f

    # ------------------------------------------------------------------ 缓存
    def _dump_state(self) -> dict:
        return {
            "facts": [f.__dict__ for f in self.facts],
            "emb_shape": list(self.emb.shape),
            "emb_b64": base64.b64encode(self.emb.astype(np.float16).tobytes()).decode("ascii"),
            "raw": self.raw._dump_state(),
            "stats": dict(self.stats),
        }

    def _load_state(self, state: dict) -> None:
        self.facts = [FactCard(**row) for row in state["facts"]]
        raw = np.frombuffer(base64.b64decode(state["emb_b64"]), dtype=np.float16)
        emb = raw.reshape(tuple(state["emb_shape"])).astype(np.float32)
        self.emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12) if emb.size else emb
        self.raw._load_state(state["raw"])
        self.stats = Counter(state.get("stats", {}))
        self._bm25 = None
        self.apply_policy()

    # ------------------------------------------------------------------ 检索
    @staticmethod
    def _line(f: FactCard) -> str:
        d = parse_session_date(f.timestamp)
        return f"- [{fmt_date(d) if d else f.timestamp}] {f.value} (ref: {f.evidence_turn})"

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        out: list[str] = []
        if self.facts:
            if self._bm25 is None:
                self._texts = [f.value for f in self.facts]
                self._bm25 = BM25Index(self._texts)
            need = max(1, top_k * self.facts_per_k)
            ranked = hybrid_rank(
                query, self._texts, bm25=self._bm25, emb=self.emb, embedder=self.embedder,
                mode=self.mode, pool=max(self.pool, need * 2), rrf_k=self.rrf_k, reranker=self.reranker,
            )
            keep = [i for i in ranked if self.facts[i].status == "active"][:need]
            if keep:
                lines = [self._line(self.facts[i]) for i in sorted(keep)]   # 按对话先后排列
                out.append("Extracted facts (chronological):\n" + "\n".join(lines))
        if self.raw_k > 0 and self.raw is not None:
            self.raw.mode, self.raw.reranker = self.mode, self.reranker
            out.extend(self.raw.retrieve(query, top_k=self.raw_k))
        return out
