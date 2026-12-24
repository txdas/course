from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from collections import Counter

from llm_client import LLMClient, count_tokens_approx
from schemas import FactCard, Turn


class BaseMemoryStore(ABC):
    def __init__(self, cache_root: str | Path, config_tag: str) -> None:
        self.cache_root = Path(cache_root)
        self.config_tag = config_tag

    def _conv_cache_path(self, conv_id: str) -> Path:
        tag_hash = hashlib.md5(self.config_tag.encode("utf-8")).hexdigest()[:8]
        out_dir = self.cache_root / f"{self.__class__.__name__}_{tag_hash}"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{conv_id}.json"

    def build_or_load(self, conv_id: str, turns: list[Turn], force_rebuild: bool = False) -> None:
        path = self._conv_cache_path(conv_id)
        if path.exists() and not force_rebuild:
            self._load_state(json.loads(path.read_text(encoding="utf-8")))
            return
        self._ingest(conv_id, turns)
        path.write_text(json.dumps(self._dump_state(), ensure_ascii=False, indent=2), encoding="utf-8")

    @abstractmethod
    def _ingest(self, conv_id: str, turns: list[Turn]) -> None: ...

    @abstractmethod
    def _dump_state(self) -> dict: ...

    @abstractmethod
    def _load_state(self, state: dict) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[str]: ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.lower())


class NaiveRAGStore(BaseMemoryStore):
    """轻量词袋 TF-IDF 占位实现；替换 _embed 即可接入真实 Embedding 模型。"""

    def __init__(self, cache_root: str | Path, chunk_size: int = 4) -> None:
        super().__init__(cache_root, config_tag=f"naive_rag_c{chunk_size}_v2")
        self.chunk_size = chunk_size
        self.chunks: list[dict] = []

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self.chunks = []
        for i in range(0, len(turns), self.chunk_size):
            batch = turns[i : i + self.chunk_size]
            ts = batch[0].timestamp if batch else ""
            lines = [f"[{t.dia_id} | {t.session_id} | {t.timestamp}] {t.speaker}: {t.text}" for t in batch]
            text = "\n".join(lines)
            self.chunks.append({"chunk_id": f"{conv_id}_{i}", "timestamp": ts, "text": text})



    def _dump_state(self) -> dict:
        return {"chunk_size": self.chunk_size, "chunks": self.chunks}

    def _load_state(self, state: dict) -> None:
        self.chunk_size = state["chunk_size"]
        self.chunks = state["chunks"]

    def _build_bm25(self) -> None:
        self._tf = [Counter(_tokenize(c["text"])) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avgdl = sum(self._len) / max(1, len(self._len))
        df = Counter(t for tf in self._tf for t in tf)
        n = len(self._tf)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def retrieve(self, query: str, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[str]:
        if getattr(self, "_built_for", None) is not self.chunks:   # 切换对话后重建
            self._build_bm25()
            self._built_for = self.chunks
        q = set(_tokenize(query))
        scored = []
        for i, tf in enumerate(self._tf):
            s = sum(self._idf[t] * tf[t] * (k1 + 1)
                    / (tf[t] + k1 * (1 - b + b * self._len[i] / self._avgdl))
                    for t in q if t in tf)
            scored.append((s, i))
        top = [i for s, i in sorted(scored, reverse=True)[:top_k] if s > 0]
        return [self.chunks[i]["text"] for i in sorted(top)]       # 按时间顺序，利于时序题



class StructuredMemoryStore(BaseMemoryStore):
    """
    结构化记忆索引骨架：双路保存 FactCard 与原始片段。
    Day 3 可在此接入 LLM 抽取与 (subject, attribute) 时序覆盖/冲突标记。
    """

    def __init__(self, cache_root: str | Path, llm: LLMClient | None = None) -> None:
        super().__init__(cache_root, config_tag="structured_mem_v2")
        self.llm = llm
        self.facts: list[FactCard] = []
        self.fallback_rag = NaiveRAGStore(cache_root=Path(cache_root) / "raw_fallback", chunk_size=6)

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self.fallback_rag._ingest(conv_id, turns)
        self.facts = []
        # 占位抽取：保留对话中的关键陈述作为初始 FactCard；可替换为 JSON Schema LLM 抽取
        for t in turns:
            if len(t.text) >= 12:
                self.facts.append(
                    FactCard(
                        fact_id=f"{conv_id}_{t.turn_idx}",
                        subject=t.speaker,
                        attribute="statement",
                        value=t.text,
                        timestamp=t.timestamp,
                        evidence_turn=t.dia_id or f"{t.session_id}#{t.turn_idx}",
                        status="active",
                    )
                )

    def _dump_state(self) -> dict:
        return {
            "facts": [f.__dict__ for f in self.facts],
            "chunks": self.fallback_rag.chunks,
        }

    def _load_state(self, state: dict) -> None:
        self.facts = [FactCard(**row) for row in state.get("facts", [])]
        self.fallback_rag.chunks = state.get("chunks", [])

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        q_tokens = set(_tokenize(query))
        active_facts = [f for f in self.facts if f.status == "active"]
        scored = []
        for f in active_facts:
            tokens = _tokenize(f"{f.subject} {f.attribute} {f.value}")
            overlap = sum(1 for tok in tokens if tok in q_tokens)
            scored.append((overlap, f"[{f.timestamp}] {f.subject}: {f.value} (ref={f.evidence_turn})"))
        scored.sort(key=lambda x: x[0], reverse=True)
        fact_hits = [line for score, line in scored[:top_k] if score > 0]
        raw_hits = self.fallback_rag.retrieve(query, top_k=max(1, top_k // 2))
        return fact_hits + raw_hits


def estimate_context_tokens(contexts: list[str]) -> int:
    return sum(count_tokens_approx(c) for c in contexts)
