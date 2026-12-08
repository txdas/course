"""语料级 BLEU（notebook 只有人工抽样，这里补一个可复现的指标）。

公式（见实验指导书附录 A）：
    BLEU = BP * exp( sum_n w_n * log p_n )
其中 p_n 是 clipped n-gram 精确率，BP 是 brevity penalty。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class BleuResult:
    score: float
    precisions: list[float] = field(default_factory=list)
    bp: float = 1.0

    def __str__(self) -> str:
        ps = " ".join(f"p{i}={p:.3f}" for i, p in enumerate(self.precisions, 1))
        return f"BLEU-{len(self.precisions)}={self.score:.4f} ({ps})"


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(
    hypotheses: Sequence[Sequence[str]],
    references: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: float = 0.0,
) -> BleuResult:
    """语料级 BLEU；hypotheses/references 均为 token 序列（与分词粒度一致）。"""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses 与 references 数量必须一致")

    matches = [0] * max_n
    totals = [0] * max_n
    hyp_len = ref_len = 0

    for hyp, ref in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            hyp_counts = _ngrams(hyp, n)
            ref_counts = _ngrams(ref, n)
            for gram, count in hyp_counts.items():
                matches[n - 1] += min(count, ref_counts.get(gram, 0))
            totals[n - 1] += max(len(hyp) - n + 1, 0)

    if hyp_len == 0 or ref_len == 0:
        return BleuResult(0.0, [0.0] * max_n, 0.0)

    precisions = [
        (m + smooth) / (t + smooth) if t > 0 else 0.0
        for m, t in zip(matches, totals)
    ]
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)

    if min(precisions) <= 0.0:
        return BleuResult(0.0, precisions, bp)

    score = bp * math.exp(sum(math.log(p) for p in precisions) / max_n)
    return BleuResult(score, precisions, bp)
