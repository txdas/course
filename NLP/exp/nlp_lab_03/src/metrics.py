"""实体级评估：BIO 解码、span 抽取、strict P/R/F1 与错误类型归因。"""
from collections import Counter

from .dataset import ENTITY_TYPES, ID2LABEL


def decode_to_chars(word_ids, pred_ids, n_chars: int) -> list:
    """把子词级预测还原成字符级 BIO 标签序列。"""
    tags, prev_word = ["O"] * n_chars, None
    for pos, word_id in enumerate(word_ids):
        if word_id is None or word_id >= n_chars:
            continue
        if word_id != prev_word:
            tags[word_id] = ID2LABEL[pred_ids[pos]]
        prev_word = word_id
    return tags


def extract_spans(tags: list) -> set:
    """BIO → (start, end_exclusive, type) 集合；孤立的 I-X 按 B-X 起头处理。"""
    spans, start, cur_type = set(), None, None
    for i, tag in enumerate(tags + ["O"]):
        prefix = tag[0] if tag != "O" else "O"
        etype = tag[2:] if tag != "O" else None
        if prefix == "B" or (prefix == "I" and cur_type != etype):
            if start is not None:
                spans.add((start, i, cur_type))
            start, cur_type = i, etype
        elif prefix == "I":
            pass
        else:  # O 或越界哨兵
            if start is not None:
                spans.add((start, i, cur_type))
                start, cur_type = None, None
    return spans


def span_metrics(gold_sets: list, pred_sets: list) -> dict:
    """实体级严格匹配：micro P/R/F1 与各实体类型指标。"""
    per_type = {}
    for etype in ENTITY_TYPES:
        tp = sum(len({s for s in g if s[2] == etype} & {s for s in p if s[2] == etype})
                 for g, p in zip(gold_sets, pred_sets))
        n_gold = sum(len([s for s in g if s[2] == etype]) for g in gold_sets)
        n_pred = sum(len([s for s in p if s[2] == etype]) for p in pred_sets)
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_type[etype] = {
            "type": etype,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": n_gold,
            "predicted": n_pred,
            "tp": tp,
        }

    tp = sum(v["tp"] for v in per_type.values())
    n_gold = sum(v["support"] for v in per_type.values())
    n_pred = sum(v["predicted"] for v in per_type.values())
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    micro_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    macro_f1 = sum(v["f1"] for v in per_type.values()) / len(per_type)
    summary = {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "micro_f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "tp": tp,
        "n_gold": n_gold,
        "n_pred": n_pred,
    }
    return {"summary": summary, "per_type": per_type}


def attribute_errors(gold_sets: list, pred_sets: list) -> tuple:
    """错误归因：漏检 FN、误检 FP、边界偏移、类型混淆（按重叠贪心配对）。"""
    counts = Counter()
    for gold, pred in zip(gold_sets, pred_sets):
        unmatched_gold = sorted(gold - pred)
        unmatched_pred = sorted(pred - gold)
        for g in unmatched_gold:
            best, best_overlap = None, 0
            for p in unmatched_pred:
                overlap = min(g[1], p[1]) - max(g[0], p[0])
                if overlap > best_overlap:
                    best, best_overlap = p, overlap
            if best is None:
                counts["漏检 FN"] += 1
                continue
            unmatched_pred.remove(best)
            counts["边界偏移"] += 1 if g[2] == best[2] else 0
            counts["类型混淆"] += 1 if g[2] != best[2] else 0
        counts["误检 FP"] += len(unmatched_pred)
    return counts
