"""轻量预训练编码器 + 序列标注分类头。"""
from transformers import AutoModelForTokenClassification

from .dataset import TAGS


def build_model(model_name: str):
    """加载预训练编码器，替换为 7 类（BIO）token 分类头。"""
    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(TAGS),
        id2label={i: t for i, t in enumerate(TAGS)},
        label2id={t: i for i, t in enumerate(TAGS)},
    )
