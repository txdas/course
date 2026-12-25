"""检索组件：BM25、Ollama 向量嵌入、RRF 融合、交叉编码器重排。

依赖：numpy；向量嵌入需要 `pip install ollama` 且 `ollama pull bge-m3`；
重排需要 `pip install sentence-transformers`（首次运行会从 Hugging Face 下载模型）。
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """标准 BM25（Okapi）。一个 chunk 列表对应一个索引。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.dl = np.array([sum(tf.values()) for tf in self.tf], dtype=np.float64)
        self.avgdl = float(self.dl.mean()) if len(docs) else 1.0
        df = Counter(t for tf in self.tf for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        terms = set(tokenize(query))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1.0 - self.b + self.b * self.dl[i] / max(self.avgdl, 1e-9))
            for t in terms:
                f = tf.get(t)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1.0) / (f + norm)
        return out


class OllamaEmbedder:
    """通过 Ollama 原生接口取向量，输出已做 L2 归一化。

    bge-m3 不需要前缀；nomic-embed-text 通常需要
    query_prefix="search_query: "、doc_prefix="search_document: "；
    mxbai-embed-large 的查询侧通常需要
    "Represent this sentence for searching relevant passages: "。
    """

    def __init__(
        self,
        model: str = "bge-m3",
        host: str | None = None,
        batch_size: int = 32,
        query_prefix: str = "",
        doc_prefix: str = "",
        keep_alive: str = "30m",
    ) -> None:
        from ollama import Client

        self.model = model
        self.batch_size = batch_size
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.keep_alive = keep_alive
        host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/").removesuffix("/v1")
        self.client = Client(host=host, timeout=120.0)
        self._qcache: dict[str, np.ndarray] = {}   # 同一个问题在多种配置下只嵌入一次

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prefix = self.query_prefix if is_query else self.doc_prefix
        todo = [t for t in dict.fromkeys(texts) if not (is_query and t in self._qcache)]
        new: dict[str, np.ndarray] = {}
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i : i + self.batch_size]
            resp = self.client.embed(
                model=self.model,
                input=[prefix + t for t in batch],
                keep_alive=self.keep_alive,
            )
            vecs = np.asarray(resp.embeddings, dtype=np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            new.update(zip(batch, vecs))
        if is_query:
            self._qcache.update(new)
            return np.stack([self._qcache[t] for t in texts])
        return np.stack([new[t] for t in texts])


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion：只看名次，不需要对齐不同打分的量纲。"""
    score: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[i] += 1.0 / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


class CrossEncoderReranker:
    """交叉编码器重排（默认 bge-reranker-v2-m3，多语言）。

    官方 Ollama 目前没有 rerank 接口，这里用 sentence-transformers 在本地跑。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("重排需要先 pip install sentence-transformers") from exc
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        s = self.model.predict(
            [(query, d) for d in docs], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(x) for x in s]


def hybrid_rank(
    query: str,
    texts: list[str],
    *,
    bm25: "BM25Index | None",
    emb: np.ndarray,
    embedder,
    mode: str = "hybrid",
    pool: int = 30,
    rrf_k: int = 60,
    reranker=None,
) -> list[int]:
    """对一组文本做 BM25 / 向量 / 混合 排序，可选重排；返回按相关性排序的下标。

    HybridRAGStore.rank 是同样逻辑；这里抽成函数供抽取式记忆层复用。
    """
    if mode not in ("bm25", "dense", "hybrid"):
        raise ValueError(f"未知 mode: {mode}")
    if not texts:
        return []
    lists: list[list[int]] = []
    if mode in ("bm25", "hybrid"):
        s = bm25.scores(query)
        lists.append([int(i) for i in np.argsort(-s, kind="stable")[:pool] if s[i] > 0])
    if mode in ("dense", "hybrid"):
        s = emb @ embedder.embed([query], is_query=True)[0]
        lists.append([int(i) for i in np.argsort(-s, kind="stable")[:pool]])
    ranked = lists[0] if len(lists) == 1 else rrf_fuse(lists, rrf_k)
    if reranker is not None and ranked:
        cand = ranked[:pool]
        sc = np.asarray(reranker.score(query, [texts[i] for i in cand]))
        ranked = [cand[j] for j in np.argsort(-sc, kind="stable")]
    return ranked
