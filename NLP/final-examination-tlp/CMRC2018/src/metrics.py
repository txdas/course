import re
import string
from collections import Counter


def normalize_zh_answer(text: str) -> str:
    """规范化中文答案文本：去除空白字符及常见中英文标点。"""
    if not text:
        return ""
    # 去除空白
    text = re.sub(r"\s+", "", text)
    # 去除中英文标点
    zh_punct = "！？。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～、—‘’“”《》【】〔〕…"
    en_punct = string.punctuation
    table = str.maketrans("", "", zh_punct + en_punct)
    return text.translate(table).lower()


def char_f1(pred: str, gold: str) -> float:
    pred_norm = normalize_zh_answer(pred)
    gold_norm = normalize_zh_answer(gold)
    if not pred_norm and not gold_norm:
        return 1.0
    if not pred_norm or not gold_norm:
        return 0.0

    pred_chars = list(pred_norm)
    gold_chars = list(gold_norm)
    common = Counter(pred_chars) & Counter(gold_chars)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_chars)
    recall = num_same / len(gold_chars)
    return 2 * precision * recall / (precision + recall)


def char_em(pred: str, gold: str) -> float:
    return 1.0 if normalize_zh_answer(pred) == normalize_zh_answer(gold) else 0.0


def evaluate_predictions(predictions: dict[str, str], references: dict[str, list[str]]) -> dict[str, float]:
    """
    predictions: {q_id: pred_text}
    references:  {q_id: [gold_text_1, gold_text_2, ...]}
    """
    em_scores, f1_scores = [], []
    for q_id, gold_list in references.items():
        pred = predictions.get(q_id, "")
        best_em = max(char_em(pred, g) for g in gold_list)
        best_f1 = max(char_f1(pred, g) for g in gold_list)
        em_scores.append(best_em)
        f1_scores.append(best_f1)

    n = max(len(references), 1)
    return {
        "em": round(sum(em_scores) / n * 100, 2),
        "f1": round(sum(f1_scores) / n * 100, 2),
    }
