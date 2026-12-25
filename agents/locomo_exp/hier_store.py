"""层次化 + 时间结构记忆：时间有序的记忆树（turn → episode → session）。

结构：
  - session：对话本身的自然分段，带日期（时间包含关系）；
  - episode：session 内按主题切出的"连续片段"（语义边界检测或定长），每个 episode 覆盖连续的若干轮；
  - 叶子是原始对话轮次。每个节点可附带 LLM 摘要，但摘要只用于"找路"，最终给回答模型的仍是原文。
检索：
  1. 对 episode 与 session 分别做 BM25+向量混合检索，得到局部相关度；
  2. 问题里出现明确日期（如 "May 2023"）时，对时间区间重叠的节点加先验；
  3. 沿树结构（父子）与时间邻接（前后 episode / 前后 session）做有限步相关度传播；
  4. 取得分最高的若干 episode，在 token 预算内贪心选取，最后按时间顺序输出。

思路借鉴"层次化 + 时间有序"的记忆树（如 SegTreeMem、TiMem 一类工作），但这是一个简化的通用实现，
不是任何一篇论文的复现，超参数需要用自己的数据调。
"""
from __future__ import annotations

import base64
import calendar
import logging
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from retrieval import BM25Index, hybrid_rank
from schemas import Turn
from stores import BaseMemoryStore, estimate_context_tokens
from timeutil import MONTHS, fmt_date, parse_session_date

try:
    from tqdm import tqdm
except ImportError:  # 没装 tqdm 时退化为普通迭代
    tqdm = None  # type: ignore[assignment]

logger = logging.getLogger("locomo_exp")

PROMPT_VERSION = "v1"   # 改摘要提示词时同步修改，缓存会自动换目录

EPISODE_SYSTEM = (
    "You write short memory notes. Summarize the conversation excerpt in 1-2 English sentences. "
    "Name the people (never 'I', 'he' or 'she'). Keep concrete details such as places, objects, titles, "
    "numbers, plans and feelings about specific things. Keep time phrases exactly as said (e.g. 'last Friday'). "
    "Do not add anything that is not in the excerpt. Output only the summary."
)
SESSION_SYSTEM = (
    "You merge notes from one conversation session into a short overview of 3-5 English sentences. "
    "Keep names, places, titles, numbers, plans and time phrases. The first sentence must state the single "
    "most important thing that happened. Output only the overview."
)

_MONTH_RE = "|".join(MONTHS)
_ORDER_RE = re.compile(
    r"\b(before|after|first|earliest|latest|earlier|later|between|since|until|how long|ago|order|most recent|recently)\b",
    re.I,
)


# ---------------------------------------------------------------- 纯函数
def query_windows(query: str, years: list[int]) -> list[tuple[date, date]]:
    """从问题里抽取明确的时间区间；只认规范写法，月份名需首字母大写（避免把情态动词 may 当成五月）。"""
    wins: list[tuple[date, date]] = []
    q = query

    def blank(m: re.Match) -> str:
        return " " * (m.end() - m.start())

    patterns = (
        (rf"\b(\d{{1,2}})(?:st|nd|rd|th)? ({_MONTH_RE}),? (\d{{4}})\b", "dmy"),
        (rf"\b({_MONTH_RE}) (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b", "mdy"),
    )
    for pat, kind in patterns:
        for m in re.finditer(pat, q):
            if kind == "dmy":
                d, mon, y = int(m.group(1)), m.group(2), int(m.group(3))
            else:
                mon, d, y = m.group(1), int(m.group(2)), int(m.group(3))
            try:
                day = date(y, MONTHS.index(mon) + 1, d)
            except ValueError:
                continue
            wins.append((day, day))
        q = re.sub(pat, blank, q)

    pat = rf"\b({_MONTH_RE}),? (\d{{4}})\b"
    for m in re.finditer(pat, q):
        y, mi = int(m.group(2)), MONTHS.index(m.group(1)) + 1
        wins.append((date(y, mi, 1), date(y, mi, calendar.monthrange(y, mi)[1])))
    q = re.sub(pat, blank, q)

    pat = rf"\b({_MONTH_RE})\b"
    for m in re.finditer(pat, q):
        mi = MONTHS.index(m.group(1)) + 1
        for y in years:
            wins.append((date(y, mi, 1), date(y, mi, calendar.monthrange(y, mi)[1])))
    q = re.sub(pat, blank, q)

    for m in re.finditer(r"\b(19\d{2}|20\d{2})\b", q):
        y = int(m.group(1))
        wins.append((date(y, 1, 1), date(y, 12, 31)))
    return wins


def _overlaps(d: date | None, wins: list[tuple[date, date]]) -> bool:
    return d is not None and any(a <= d <= b for a, b in wins)


def propagate(s0: np.ndarray, W: np.ndarray, alpha: float, horizon: int) -> np.ndarray:
    """有限步相关度传播：s̃ = Σ_k α^k s^(k) / Σ_k α^k，s^(k+1) = Wᵀ s^(k)（W 行归一化，质量守恒）。"""
    out = s0.astype(np.float64).copy()
    cur, norm = out.copy(), 1.0
    for k in range(1, horizon + 1):
        cur = W.T @ cur
        out += (alpha ** k) * cur
        norm += alpha ** k
    return out / norm


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return (m.group(1) if m else text)[:200]


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(arr.astype(np.float16).tobytes()).decode("ascii")


def _unb64(data: str, shape) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(data), dtype=np.float16)
    emb = raw.reshape(tuple(shape)).astype(np.float32)
    if emb.size:
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return emb


# ---------------------------------------------------------------- 记忆树
class HierTimeStore(BaseMemoryStore):
    """时间有序的层次化记忆树。

    建库参数（改动会换缓存目录）：segmentation、episode_size、min/max_episode、seg_alpha、min_dip、
    summary_in_index、llm、embedder。
    其余（mode、reranker、alpha、horizon、session_weight、temporal_weight、w_parent、w_adjacent、
    use_temporal、use_timeline、include_summaries、token_budget）都是查询期参数，可随时修改。
    llm=None 时不生成摘要（也是一个有用的消融：只用结构，不用摘要）。
    """

    def __init__(
        self,
        cache_root: str | Path,
        *,
        embedder,
        llm=None,
        segmentation: str = "semantic",      # semantic | fixed
        episode_size: int = 6,
        min_episode: int = 3,
        max_episode: int = 10,
        seg_alpha: float = 0.5,
        min_dip: float = 0.05,
        summary_in_index: bool = True,
        mode: str = "hybrid",
        reranker=None,
        pool: int = 30,
        rrf_k: int = 60,
        rank_c: float = 5.0,
        alpha: float = 0.5,
        horizon: int = 2,
        session_weight: float = 0.5,
        temporal_weight: float = 0.5,
        w_parent: float = 1.0,
        w_adjacent: float = 0.5,
        use_temporal: bool = True,
        use_timeline: bool = True,
        include_summaries: bool = False,
        token_budget: int = 2500,
    ) -> None:
        llm_tag = re.sub(r"[^\w.-]", "-", str(getattr(llm, "model", "nollm"))) if llm is not None else "nollm"
        emb_tag = re.sub(r"[^\w.-]", "-", embedder.model)
        super().__init__(
            cache_root,
            config_tag=(f"hier_{llm_tag}_{emb_tag}_{segmentation}{episode_size}-{min_episode}-{max_episode}"
                        f"-{seg_alpha}-{min_dip}_s{int(summary_in_index)}_{PROMPT_VERSION}"),
        )
        self.embedder, self.llm = embedder, llm
        self.segmentation, self.episode_size = segmentation, episode_size
        self.min_ep, self.max_ep, self.seg_alpha, self.min_dip = min_episode, max_episode, seg_alpha, min_dip
        self.summary_in_index = summary_in_index
        self.mode, self.reranker, self.pool, self.rrf_k, self.rank_c = mode, reranker, pool, rrf_k, rank_c
        self.alpha, self.horizon = alpha, horizon
        self.session_weight, self.temporal_weight = session_weight, temporal_weight
        self.w_parent, self.w_adjacent = w_parent, w_adjacent
        self.use_temporal, self.use_timeline = use_temporal, use_timeline
        self.include_summaries, self.token_budget = include_summaries, token_budget

        self.lines: list[str] = []
        self.sessions: list[dict] = []   # session_id, timestamp, summary, gist
        self.episodes: list[dict] = []   # session_idx, start, end(开区间), summary
        self.ep_emb = np.zeros((0, 0), dtype=np.float32)
        self.s_emb = np.zeros((0, 0), dtype=np.float32)
        self.stats: Counter = Counter()
        self._indexed = False

    # ------------------------------------------------------------ 分段
    def _fixed(self, n: int) -> list[int]:
        starts = list(range(0, n, self.episode_size))
        if len(starts) > 1 and n - starts[-1] < self.min_ep:
            starts.pop()
        return starts

    def _segment(self, vecs: np.ndarray | None, n: int) -> list[int]:
        """返回会话内各 episode 的起点（含 0）。语义分段：相邻窗口相似度的低谷处切开。"""
        if n <= self.min_ep:
            return [0]
        if self.segmentation != "semantic" or vecs is None:
            return self._fixed(n)
        b = 2
        sims = np.zeros(n - 1)
        for g in range(1, n):
            left, right = vecs[max(0, g - b):g].mean(0), vecs[g:g + b].mean(0)
            sims[g - 1] = float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12))
        thr = sims.mean() - self.seg_alpha * sims.std()
        # 既要低于相对阈值，也要比平均相似度低出至少 min_dip：避免在同一话题内部按噪声乱切
        cands = sorted((g for g in range(1, n) if sims[g - 1] < thr and sims.mean() - sims[g - 1] >= self.min_dip),
                       key=lambda g: sims[g - 1])
        chosen: list[int] = []
        for g in cands:                                     # 最低谷优先，且与已选边界/两端至少相隔 min_ep
            if all(abs(g - c) >= self.min_ep for c in [0, n] + chosen):
                chosen.append(g)
        bounds = sorted([0] + chosen) + [n]
        starts: list[int] = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            length = e - s
            if length > self.max_ep:                        # 过长的段均匀拆开
                parts = math.ceil(length / self.max_ep)
                step = length / parts
                starts.extend(s + round(i * step) for i in range(parts))
            else:
                starts.append(s)
        return starts

    # ------------------------------------------------------------ 摘要
    def _llm_text(self, system: str, user: str) -> str:
        self.stats["llm_calls"] += 1
        resp = self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        text = re.sub(r"^(summary|overview)\s*:\s*", "", resp["content"].strip(), flags=re.I)
        return " ".join(text.split())

    def _summarize(self) -> None:
        eps = tqdm(self.episodes, desc="episode summaries", unit="ep") if tqdm is not None else self.episodes
        for ep in eps:
            ts = self.sessions[ep["session_idx"]]["timestamp"] or "unknown"
            excerpt = "\n".join(self.lines[ep["start"]:ep["end"]])
            ep["summary"] = self._llm_text(EPISODE_SYSTEM, f"Session date: {ts}\nExcerpt:\n{excerpt}")
        for si, s in enumerate(self.sessions):
            mine = [ep for ep in self.episodes if ep["session_idx"] == si and ep["summary"]]
            if not mine:
                s["summary"] = ""
            elif len(mine) == 1:
                s["summary"] = mine[0]["summary"]
            else:
                notes = "\n".join(f"- {ep['summary']}" for ep in mine)
                s["summary"] = self._llm_text(SESSION_SYSTEM, f"Session date: {s['timestamp'] or 'unknown'}\nNotes:\n{notes}")
            s["gist"] = _first_sentence(s["summary"]) if s["summary"] else ""

    # ------------------------------------------------------------ 建库
    def _raw(self, ep: dict) -> str:
        return "\n".join(re.sub(r"^\[[^\]]*\]\s*", "", l) for l in self.lines[ep["start"]:ep["end"]])

    def _make_texts(self) -> None:
        def head(s: dict) -> str:
            d = parse_session_date(s["timestamp"])
            return fmt_date(d) if d else s["timestamp"]

        self._ep_texts = []
        for ep in self.episodes:
            s = self.sessions[ep["session_idx"]]
            parts = [head(s)]
            if self.summary_in_index and ep["summary"]:
                parts.append(ep["summary"])
            parts.append(self._raw(ep))
            self._ep_texts.append("\n".join(parts))
        self._s_texts = []
        for si, s in enumerate(self.sessions):
            if s["summary"] and self.summary_in_index:
                body = s["summary"]
            else:
                body = "\n".join(self._raw(ep) for ep in self.episodes if ep["session_idx"] == si)[:6000]
            self._s_texts.append(f"{head(s)}\n{body}")

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self.stats = Counter()
        self.lines = [f"[{t.dia_id}] {t.speaker}: {t.text}" for t in turns]
        self.sessions, self.episodes = [], []
        turn_vecs = None
        if self.segmentation == "semantic" and turns:
            turn_vecs = self.embedder.embed([f"{t.speaker}: {t.text}" for t in turns])
        lo = 0
        while lo < len(turns):
            sid = turns[lo].session_id
            hi = lo
            while hi < len(turns) and turns[hi].session_id == sid:
                hi += 1
            si = len(self.sessions)
            self.sessions.append({"session_id": sid, "timestamp": turns[lo].timestamp, "summary": "", "gist": ""})
            starts = self._segment(turn_vecs[lo:hi] if turn_vecs is not None else None, hi - lo)
            for a, b in zip(starts, starts[1:] + [hi - lo]):
                self.episodes.append({"session_idx": si, "start": lo + a, "end": lo + b, "summary": ""})
            lo = hi
        if self.llm is not None and self.episodes:
            self._summarize()
        self._make_texts()
        self.ep_emb = self.embedder.embed(self._ep_texts)
        self.s_emb = self.embedder.embed(self._s_texts)
        self.stats.update(sessions=len(self.sessions), episodes=len(self.episodes))
        self._indexed = False
        logger.info("[%s] 记忆树：%s", conv_id, dict(self.stats))

    # ------------------------------------------------------------ 缓存
    def _dump_state(self) -> dict:
        return {
            "lines": self.lines, "sessions": self.sessions, "episodes": self.episodes,
            "ep_shape": list(self.ep_emb.shape), "ep_b64": _b64(self.ep_emb),
            "s_shape": list(self.s_emb.shape), "s_b64": _b64(self.s_emb),
            "stats": dict(self.stats),
        }

    def _load_state(self, state: dict) -> None:
        self.lines, self.sessions, self.episodes = state["lines"], state["sessions"], state["episodes"]
        self.ep_emb = _unb64(state["ep_b64"], state["ep_shape"])
        self.s_emb = _unb64(state["s_b64"], state["s_shape"])
        self.stats = Counter(state.get("stats", {}))
        self._make_texts()
        self._indexed = False

    # ------------------------------------------------------------ 索引
    def _ensure_index(self) -> None:
        if self._indexed:
            return
        ne, ns = len(self.episodes), len(self.sessions)
        self._ep_bm25 = BM25Index(self._ep_texts)
        self._s_bm25 = BM25Index(self._s_texts)
        sdates = [parse_session_date(s["timestamp"]) for s in self.sessions]
        self._node_dates = [sdates[ep["session_idx"]] for ep in self.episodes] + sdates
        self._years = sorted({d.year for d in sdates if d is not None})
        A = np.zeros((ne + ns, ne + ns))
        for e, ep in enumerate(self.episodes):
            s = ne + ep["session_idx"]
            A[e, s] = A[s, e] = self.w_parent
            if e + 1 < ne:
                same = self.episodes[e + 1]["session_idx"] == ep["session_idx"]
                A[e, e + 1] = A[e + 1, e] = self.w_adjacent * (1.0 if same else 0.5)
        for s in range(ns - 1):
            A[ne + s, ne + s + 1] = A[ne + s + 1, ne + s] = self.w_adjacent
        deg = A.sum(axis=1, keepdims=True)
        deg[deg == 0] = 1.0
        self._W = A / deg
        self._indexed = True

    def _rank_vec(self, ranked: list[int], n: int) -> np.ndarray:
        v = np.zeros(n)
        for r, i in enumerate(ranked):
            v[i] = 1.0 / (self.rank_c + r)
        total = v.sum()
        return v / total if total > 0 else v

    # ------------------------------------------------------------ 检索
    def _render(self, e: int) -> str:
        ep = self.episodes[e]
        s = self.sessions[ep["session_idx"]]
        head = f"## {s['session_id']} | {s['timestamp']}"
        if self.include_summaries and ep["summary"]:
            head += f"\nSummary: {ep['summary']}"
        return head + "\n" + "\n".join(self.lines[ep["start"]:ep["end"]])

    def _timeline(self) -> str:
        rows = []
        for s in self.sessions:
            if s["gist"]:
                d = parse_session_date(s["timestamp"])
                rows.append(f"- {fmt_date(d) if d else s['timestamp']}: {s['gist']}")
        return "Conversation timeline (one line per session):\n" + "\n".join(rows) if rows else ""

    def scores(self, query: str) -> np.ndarray:
        """返回每个节点（先 episode 后 session）的最终得分，便于调试与消融。"""
        self._ensure_index()
        ne, ns = len(self.episodes), len(self.sessions)
        ep_rank = hybrid_rank(query, self._ep_texts, bm25=self._ep_bm25, emb=self.ep_emb,
                              embedder=self.embedder, mode=self.mode, pool=self.pool,
                              rrf_k=self.rrf_k, reranker=self.reranker)
        s0 = np.zeros(ne + ns)
        s0[:ne] = self._rank_vec(ep_rank, ne)
        if self.session_weight > 0:
            s_rank = hybrid_rank(query, self._s_texts, bm25=self._s_bm25, emb=self.s_emb,
                                 embedder=self.embedder, mode=self.mode, pool=ns, rrf_k=self.rrf_k)
            s0[ne:] = self.session_weight * self._rank_vec(s_rank, ns)
        if self.use_temporal and self.temporal_weight > 0:
            wins = query_windows(query, self._years)
            if wins:
                tau = np.array([1.0 if _overlaps(d, wins) else 0.0 for d in self._node_dates])
                if tau.sum() > 0:
                    s0 += self.temporal_weight * tau / tau.sum()
        return propagate(s0, self._W, self.alpha, self.horizon) if self.horizon > 0 else s0

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        ne = len(self.episodes)
        if ne == 0:
            return []
        s = self.scores(query)
        budget, prefix = self.token_budget, []
        if self.use_timeline and _ORDER_RE.search(query):
            tl = self._timeline()
            cost = estimate_context_tokens([tl]) if tl else 0
            if tl and cost <= budget * 0.3:
                prefix.append(tl)
                budget -= cost
        chosen: list[int] = []
        used = 0
        for e in sorted(range(ne), key=lambda i: (-s[i], i)):
            if s[e] <= 0:
                break
            cost = estimate_context_tokens([self._render(e)])
            if chosen and used + cost > budget:
                continue                                  # 放不下就找更小的
            chosen.append(e)
            used += cost
            if len(chosen) >= top_k:
                break
        return prefix + [self._render(e) for e in sorted(chosen)]   # 按时间顺序输出
