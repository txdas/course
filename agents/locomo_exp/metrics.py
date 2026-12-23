from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from schemas import EvalRecord


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_text(pred).split()
    g_toks = _normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_counts: dict[str, int] = {}
    for t in p_toks:
        p_counts[t] = p_counts.get(t, 0) + 1
    overlap = 0
    for t in g_toks:
        if p_counts.get(t, 0) > 0:
            overlap += 1
            p_counts[t] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_toks)
    recall = overlap / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def save_records(records: list[EvalRecord], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.__dict__, ensure_ascii=False) + "\n")


def summarize_records(records: list[EvalRecord]) -> dict:
    by_method_cat: dict[tuple[str, str], list[EvalRecord]] = defaultdict(list)
    by_method_all: dict[str, list[EvalRecord]] = defaultdict(list)

    for r in records:
        by_method_cat[(r.method, r.category)].append(r)
        by_method_all[r.method].append(r)

    summary = {}
    for method, items in by_method_all.items():
        cats = sorted({r.category for r in items})
        cat_stats = {}
        for c in cats:
            sub = by_method_cat[(method, c)]
            cat_stats[c] = {
                "n": len(sub),
                "avg_f1": round(sum(x.f1 for x in sub) / len(sub), 4),
                "avg_prompt_tokens": round(sum(x.prompt_tokens for x in sub) / len(sub), 1),
                "avg_retrieved_tokens": round(sum(x.retrieved_tokens for x in sub) / len(sub), 1),
            }
        summary[method] = {
            "n": len(items),
            "overall_f1": round(sum(x.f1 for x in items) / len(items), 4),
            "total_tokens": sum(x.total_tokens for x in items),
            "avg_prompt_tokens": round(sum(x.prompt_tokens for x in items) / len(items), 1),
            "by_category": cat_stats,
        }
    return summary
