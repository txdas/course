"""腾讯 AI Lab 预训练中文词向量加载。"""
from pathlib import Path

from gensim.models import KeyedVectors

from .utils import TENCENT_PATH


def load_tencent(path: Path = TENCENT_PATH, limit: int | None = None) -> KeyedVectors:
    """加载腾讯 AI Lab 中文词向量（文本头 + float32 二进制格式）。

    ``light`` 版包含 143,613 个词、200 维向量。
    """
    return KeyedVectors.load_word2vec_format(str(path), binary=True, limit=limit)
