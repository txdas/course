import string
from collections import Counter, defaultdict
import json
import re
from pathlib import Path
from schemas import EvalRecord



def _normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]", " ", s)
    return " ".join(s.split())

try:
    from nltk.stem import PorterStemmer
    _stem = PorterStemmer().stem
except ImportError:                     # 没装 nltk 则不做词干化，分数会略低于官方
    def _stem(w: str) -> str:
        return w

REFUSALS = ("no information available", "not mentioned")

def is_refusal(pred: str) -> bool:
    return any(k in pred.lower() for k in REFUSALS)

def _tokens(s: str) -> list[str]:
    s = s.lower().replace(",", "")
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return [_stem(w) for w in s.split()]

def _f1(pred: str, gold: str) -> float:
    p, g = _tokens(pred), _tokens(gold)
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)

def score_answer(pred: str, gold: str, category: str) -> float:
    if category == "adversarial":
        return float(is_refusal(pred))
    if category == "open_domain":
        gold = gold.split(";")[0].strip()
    if category == "multi_hop":
        preds = [x.strip() for x in pred.split(",")]
        golds = [x.strip() for x in gold.split(",")]
        return sum(max(_f1(p, g) for p in preds) for g in golds) / len(golds)
    return _f1(pred, gold)

def _mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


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
    by_method: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in records:
        by_method[r.method].append(r)

    summary = {}
    for method, items in by_method.items():
        main = [r for r in items if r.category != "adversarial"]
        adv = [r for r in items if r.category == "adversarial"]
        cats: dict[str, list[EvalRecord]] = defaultdict(list)
        for r in main:
            cats[r.category].append(r)
        by_cat = {
            c: {"n": len(v), "avg_f1": _mean([x.f1 for x in v]),
                "avg_prompt_tokens": _mean([x.prompt_tokens for x in v]),
                "avg_evidence_recall": _mean([x.evidence_recall for x in v if x.evidence_recall >= 0]),
                # "avg_bleu1": _mean([float(x.extra.get("bleu1", 0.0)) for x in sub]),
                "avg_retrieved_tokens": _mean([x.retrieved_tokens for x in v])}
            for c, v in sorted(cats.items())
        }
        summary[method] = {
            "n_main": len(main),
            "overall_f1": _mean([x.f1 for x in main]),          # 第1-4类微平均
            "macro_f1": _mean([s["avg_f1"] for s in by_cat.values()]),
            "refusal_rate_on_answerable": _mean([float(is_refusal(x.pred_answer)) for x in main]),
            "adversarial_acc": _mean([x.f1 for x in adv]) if adv else None,
            "total_tokens": sum(x.total_tokens for x in items),
            "avg_searches": _mean([float(x.extra.get("n_search", 0)) for x in main]) if any("n_search" in x.extra for x in main) else None,
            "by_category": by_cat,

        }
    return summary
