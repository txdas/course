"""Tatoeba cmn-eng 英中句对：清洗、分词、按源句分组划分、词表与批处理。"""
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .utils import DATA_DIR, SEED

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

_EN_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9']")


def tokenize_en(text: str) -> list:
    """英文小写化并按词/标点切分。"""
    return _EN_RE.findall(text.lower())


def tokenize_zh(text: str) -> list:
    """中文按字符切分（词表小、OOV 低，便于从零训练）。"""
    return [c for c in text if not c.isspace()]


def load_pairs(
    max_pairs: int = 15000, max_src: int = 32, max_tgt: int = 32, seed: int = SEED
) -> list:
    """读取、随机抽样并按长度过滤，返回 [(src_tokens, tgt_chars)]。"""
    rows = []
    with open(Path(DATA_DIR) / "cmn.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            src, tgt = parts[0].strip(), parts[1].strip()
            if src and tgt:
                rows.append((src, tgt))
    random.Random(seed).shuffle(rows)

    pairs = []
    for src, tgt in rows[:max_pairs]:
        src_tokens, tgt_chars = tokenize_en(src), tokenize_zh(tgt)
        if 1 <= len(src_tokens) <= max_src and 1 <= len(tgt_chars) <= max_tgt:
            pairs.append((src_tokens, tgt_chars))
    return pairs


def split_by_src(pairs: list, seed: int = SEED, ratios=(0.8, 0.1, 0.1)) -> tuple:
    """按源句分组划分，保证同一英文句的多个译法不跨划分泄漏。"""
    groups = defaultdict(list)
    for src, tgt in pairs:
        groups[tuple(src)].append(tgt)
    keys = list(groups)
    random.Random(seed).shuffle(keys)

    n = len(keys)
    n_train, n_val = int(n * ratios[0]), int(n * ratios[1])

    def collect(keys_subset):
        return [(list(k), tgt) for k in keys_subset for tgt in groups[k]]

    return (
        collect(keys[:n_train]),
        collect(keys[n_train : n_train + n_val]),
        collect(keys[n_train + n_val :]),
    )


def build_vocab(token_lists, max_size: int = 8000, min_freq: int = 2) -> dict:
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    counter = Counter(tok for tokens in token_lists for tok in tokens)
    for tok, freq in counter.most_common():
        if freq < min_freq or len(vocab) >= max_size:
            break
        vocab[tok] = len(vocab)
    return vocab


class TranslationDataset(Dataset):
    def __init__(self, pairs: list, src_vocab: dict, tgt_vocab: dict):
        self.samples = [
            (
                torch.tensor([src_vocab.get(t, UNK) for t in src], dtype=torch.long),
                torch.tensor(
                    [BOS] + [tgt_vocab.get(t, UNK) for t in tgt] + [EOS], dtype=torch.long
                ),
            )
            for src, tgt in pairs
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_batch(batch):
    srcs, tgts = zip(*batch)
    src_lens = torch.tensor([len(s) for s in srcs], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in tgts], dtype=torch.long)
    src = torch.nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=PAD)
    tgt = torch.nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=PAD)
    return src, src_lens, tgt, tgt_lens
