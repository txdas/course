"""评估：验证集 loss、语料级 BLEU、随机样例。"""

from __future__ import annotations

import random

import torch
import torch.nn as nn

from .config import Config
from .data import PairDataset
from .decode import greedy_decode, translate
from .metrics import BleuResult, corpus_bleu
from .text import Vocab


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    for batch in loader:
        src = batch.src.to(device)
        tgt_in = batch.tgt_in.to(device)
        tgt_out = batch.tgt_out.to(device)
        logits, _ = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total += loss.item()
    return total / max(len(loader), 1)


@torch.no_grad()
def evaluate_bleu(
    model: nn.Module,
    dataset: PairDataset,
    tgt_vocab: Vocab,
    cfg: Config,
    device: torch.device,
    subset: int | None = None,
) -> BleuResult:
    """在验证集前 N 条上做贪心解码，计算语料级 BLEU。"""
    model.eval()
    n = len(dataset) if subset is None else min(subset, len(dataset))
    hyps: list[list[str]] = []
    refs: list[list[str]] = []

    for i in range(n):
        pair = dataset.pairs[i]
        src = torch.tensor([dataset.src_ids[i].tolist()], dtype=torch.long, device=device)
        _, _, generated = greedy_decode(model, src, cfg.max_steps)
        hyps.append(tgt_vocab.decode(generated))
        refs.append(pair.zh_tokens)

    return corpus_bleu(hyps, refs)


@torch.no_grad()
def print_samples(
    model: nn.Module,
    dataset: PairDataset,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    cfg: Config,
    device: torch.device,
    n: int = 5,
    seed: int = 0,
) -> None:
    """随机抽几句，按 notebook 的 "> = <" 格式打印，方便人工检查。"""
    model.eval()
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(n, len(dataset)))
    for idx in indices:
        pair = dataset.pairs[idx]
        _, hyp, _ = translate(model, pair.en, src_vocab, tgt_vocab, cfg, device)
        print(f"> {pair.en}")
        print(f"= {pair.zh}")
        print(f"< {' '.join(hyp)}")
        print()
