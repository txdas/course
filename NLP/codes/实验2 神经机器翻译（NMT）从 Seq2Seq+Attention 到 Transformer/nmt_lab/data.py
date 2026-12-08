"""数据读取、过滤、词表构建与 DataLoader。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .text import EOS, PAD, SOS, Vocab, to_simplified, tokenize_en, tokenize_zh


class Batch(NamedTuple):
    src: torch.Tensor      # [B, m]
    tgt_in: torch.Tensor   # [B, n] = [<sos>] + y
    tgt_out: torch.Tensor  # [B, n] = y + [<eos>]


class SentencePair(NamedTuple):
    en: str                      # 原始英文
    zh: str                      # 原始中文（繁转简后）
    en_tokens: list[str]
    zh_tokens: list[str]


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    train_set: "PairDataset"
    val_set: "PairDataset"
    src_vocab: Vocab
    tgt_vocab: Vocab


def read_pairs(path: str) -> list[tuple[str, str]]:
    """读取 TSV（英文 \\t 中文），无表头。"""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到数据文件: {path}\n"
            "请从 Tatoeba cmn-eng 下载 cmn.txt，或通过 --data 指定路径。"
        )

    pairs: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) < 2:
                continue
            en, zh = fields[0].strip(), fields[1].strip()
            if en and zh:
                pairs.append((en, zh))
    return pairs


def prepare_pairs(
    pairs: list[tuple[str, str]], max_len: int
) -> list[SentencePair]:
    """分词 + 长度过滤。分词只做一次，供词表构建与 Dataset 复用。"""
    prepared: list[SentencePair] = []
    for en, zh in pairs:
        en_tokens = tokenize_en(en)
        zh_text = to_simplified(zh)
        zh_tokens = tokenize_zh(zh_text)
        if len(en_tokens) <= max_len and len(zh_tokens) <= max_len:
            prepared.append(SentencePair(en, zh_text, en_tokens, zh_tokens))
    return prepared


class PairDataset(Dataset):
    """把句对预先转成 id 序列，__getitem__ 时零开销。"""

    def __init__(self, pairs: list[SentencePair], src_vocab: Vocab, tgt_vocab: Vocab):
        self.pairs = pairs
        self.src_ids = [
            torch.tensor(src_vocab.encode(p.en_tokens, add_eos=True), dtype=torch.long)
            for p in pairs
        ]
        self.tgt_ids = [
            torch.tensor(tgt_vocab.encode(p.zh_tokens), dtype=torch.long)
            for p in pairs
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.src_ids[index], self.tgt_ids[index]


def collate_batch(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> Batch:
    """把变长句对 pad 成 batch，并生成 one-step offset 的输入/标签。"""
    src_list, tgt_in_list, tgt_out_list = [], [], []
    for src_ids, tgt_ids in batch:
        tgt = tgt_ids.tolist()
        src_list.append(src_ids)
        tgt_in_list.append(torch.tensor([SOS] + tgt, dtype=torch.long))
        tgt_out_list.append(torch.tensor(tgt + [EOS], dtype=torch.long))

    return Batch(
        src=pad_sequence(src_list, batch_first=True, padding_value=PAD),
        tgt_in=pad_sequence(tgt_in_list, batch_first=True, padding_value=PAD),
        tgt_out=pad_sequence(tgt_out_list, batch_first=True, padding_value=PAD),
    )


def build_data(cfg: Config) -> DataBundle:
    pairs = read_pairs(cfg.data)
    if cfg.limit > 0:
        pairs = pairs[:cfg.limit]

    filtered = prepare_pairs(pairs, cfg.max_len)
    if not filtered:
        raise RuntimeError("过滤后没有可用句对，请放宽 --max-len 或检查数据格式。")

    # 固定种子切分，保证每次运行验证集一致
    generator = torch.Generator().manual_seed(cfg.seed)
    order = torch.randperm(len(filtered), generator=generator).tolist()
    filtered = [filtered[i] for i in order]

    n_val = max(1, int(len(filtered) * cfg.val_ratio))
    n_val = min(n_val, len(filtered) - 1) if len(filtered) > 1 else 0
    val_pairs = filtered[:n_val]
    train_pairs = filtered[n_val:]

    # 词表只用训练集构建，避免验证集泄漏
    src_vocab = Vocab.build((p.en_tokens for p in train_pairs), cfg.src_vocab_size)
    tgt_vocab = Vocab.build((p.zh_tokens for p in train_pairs), cfg.tgt_vocab_size)

    train_set = PairDataset(train_pairs, src_vocab, tgt_vocab)
    val_set = PairDataset(val_pairs or train_pairs[:1], src_vocab, tgt_vocab)

    print(
        f"句对: 原始 {len(pairs)} -> 过滤后 {len(filtered)} "
        f"(训练 {len(train_set)} / 验证 {len(val_set)})"
    )
    print(f"词表: src={len(src_vocab)} tgt={len(tgt_vocab)}")

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=collate_batch, num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        collate_fn=collate_batch, num_workers=cfg.num_workers,
    )
    return DataBundle(train_loader, val_loader, train_set, val_set, src_vocab, tgt_vocab)
