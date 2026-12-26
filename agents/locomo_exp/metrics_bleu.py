"""BLEU-1（单参考：截断一元精度 × 简短惩罚），用于和 MemoryOS 论文在 LoCoMo 上报告的 F1 / BLEU-1 对齐。

注意：官方评测用 nltk 的 sentence_bleu 加平滑，零重合时会得到一个很小的正数；这里零重合直接记 0，
其余情形与单参考 BLEU-1 相同。
"""
from __future__ import annotations

import math
import re
from collections import Counter


def _toks(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def bleu1(pred: str, gold: str, category: str | None = None) -> float:
    if category == "open_domain":                       # 与 F1 保持一致：标准答案只取分号前
        gold = gold.split(";")[0]
    p, g = _toks(pred), _toks(gold)
    if not p or not g:
        return 0.0
    cg, cp = Counter(g), Counter(p)
    clipped = sum(min(c, cg[w]) for w, c in cp.items())
    if clipped == 0:
        return 0.0
    bp = 1.0 if len(p) > len(g) else math.exp(1.0 - len(g) / len(p))
    return bp * clipped / len(p)
