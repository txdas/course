"""文本规范化、分词与词表。

与 notebook 保持一致的处理口径：
  * 英文：小写 + 去重音 + 标点与单词分离，按空格切分；
  * 中文：opencc 繁转简（可选）+ jieba 分词，按空格切分；
  * 词表：<pad>=0, <sos>=1, <eos>=2, <unk>=3。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable, Sequence

import jieba

try:  # opencc 不是硬依赖：缺失时跳过繁简转换
    from opencc import OpenCC

    _CC = OpenCC("t2s")
except ImportError:  # pragma: no cover
    _CC = None


PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<sos>", "<eos>", "<unk>")


def unicode_to_ascii(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def normalize_en(text: str) -> str:
    """小写化 + 去重音 + 标点前加空格 + 压缩空白。"""
    text = unicode_to_ascii(text.lower().strip())
    text = re.sub(r"([.!?])", r" \1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def to_simplified(text: str) -> str:
    return _CC.convert(text) if _CC is not None else text


def tokenize_en(text: str) -> list[str]:
    return normalize_en(text).split()


def tokenize_zh(text: str) -> list[str]:
    return [tok for tok in jieba.cut(to_simplified(text)) if tok.strip()]


class Vocab:
    """id <-> token 双向映射（notebook 里用两个全局 dict 表示）。"""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.itos: list[str] = list(tokens)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists: Iterable[Sequence[str]], max_size: int) -> "Vocab":
        """max_size 是候选词数量上限（与 notebook 的 most_common(max_size) 对齐）。"""
        counter = Counter(tok for tokens in token_lists for tok in tokens)
        extra = [
            tok for tok, _ in counter.most_common(max_size)
            if tok not in SPECIAL_TOKENS
        ]
        return cls(list(SPECIAL_TOKENS) + extra)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(
        self,
        tokens: Sequence[str],
        add_sos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = [self.stoi.get(tok, UNK) for tok in tokens]
        if add_sos:
            ids = [SOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> list[str]:
        """把 id 还原成 token，跳过特殊符号；默认遇到 <eos> 截断。"""
        tokens: list[str] = []
        for idx in ids:
            idx = int(idx)
            if idx == EOS:
                if stop_at_eos:
                    break
                continue
            if idx in (PAD, SOS, UNK):
                continue
            tokens.append(self.itos[idx])
        return tokens
