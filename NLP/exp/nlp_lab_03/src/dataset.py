"""MSRA-NER 数据加载：CoNLL 解析、划分、字符级子词对齐与 Dataset。"""
import random
from pathlib import Path

from torch.utils.data import Dataset
from transformers import DataCollatorForTokenClassification

from .utils import DATA_DIR, SEED

TAGS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
LABEL2ID = {t: i for i, t in enumerate(TAGS)}
ID2LABEL = {i: t for i, t in enumerate(TAGS)}
ENTITY_TYPES = ["PER", "LOC", "ORG"]


def read_conll(path: Path) -> list:
    """读取 字\\t标签 格式，空行分隔句子，返回 [{chars, tags}]。"""
    sentences, current = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current:
                    sentences.append(
                        {"chars": [c for c, _ in current], "tags": [t for _, t in current]}
                    )
                    current = []
                continue
            parts = line.split("\t")
            if len(parts) == 2 and parts[1] in LABEL2ID:
                current.append((parts[0], parts[1]))
            else:
                current.append((parts[0], "O"))
    if current:
        sentences.append(
            {"chars": [c for c, _ in current], "tags": [t for _, t in current]}
        )
    return sentences


def split_sentences(sentences: list, n_train: int, n_val: int, seed: int = SEED) -> tuple:
    """从训练语料随机划分训练/验证集（固定种子，可复现）。"""
    indices = list(range(len(sentences)))
    random.Random(seed).shuffle(indices)
    train = [sentences[i] for i in indices[:n_train]]
    val = [sentences[i] for i in indices[n_train : n_train + n_val]]
    return train, val


def align_labels(word_ids, tags: list) -> list:
    """字符级标签对齐：仅每个字符的首个子词保留标签，其余（含特殊符号）置 -100。"""
    labels, prev_word = [], None
    for word_id in word_ids:
        if word_id is None:
            labels.append(-100)
        elif word_id != prev_word:
            labels.append(LABEL2ID[tags[word_id]])
        else:
            labels.append(-100)
        prev_word = word_id
    return labels


class NERDataset(Dataset):
    def __init__(self, samples: list, tokenizer, max_len: int = 128):
        self.features, self.word_ids = [], []
        self.n_chars, self.gold_tags = [], []
        for sample in samples:
            enc = tokenizer(
                sample["chars"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_len,
            )
            word_ids = enc.word_ids()
            enc["labels"] = align_labels(word_ids, sample["tags"])
            n_chars = max((w for w in word_ids if w is not None), default=-1) + 1
            self.features.append(dict(enc))
            self.word_ids.append(word_ids)
            self.n_chars.append(n_chars)
            self.gold_tags.append(sample["tags"][:n_chars])

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


def make_collator(tokenizer):
    return DataCollatorForTokenClassification(tokenizer, padding=True)
