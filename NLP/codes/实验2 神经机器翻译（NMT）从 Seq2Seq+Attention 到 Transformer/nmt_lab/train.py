"""训练循环：tqdm 进度条（含剩余时间）、warmup+cosine、验证与最佳权重。"""

from __future__ import annotations

import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from .checkpoint import build_model, save_checkpoint
from .config import Config, count_parameters, resolve_device, set_seed
from .data import build_data
from .evaluate import evaluate_bleu, evaluate_loss, print_samples
from .text import PAD


def make_optimizer(model: nn.Module, cfg: Config) -> AdamW:
    """bias / LayerNorm 不做 weight decay，其余参数（矩阵、embedding）才衰减。"""
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=cfg.lr)


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> LambdaLR:
    """线性 warmup + cosine 衰减；按 **step** 调度，而不是 notebook 的按 batch。"""

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-3, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, factor)


def train(cfg: Config) -> list[dict]:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    bundle = build_data(cfg)

    model = build_model(cfg, len(bundle.src_vocab), len(bundle.tgt_vocab)).to(device)
    print(f"设备: {device} | 模型: {cfg.model} | 可训练参数: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD, label_smoothing=cfg.label_smoothing
    )
    optimizer = make_optimizer(model, cfg)

    steps_per_epoch = len(bundle.train_loader)
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = make_scheduler(optimizer, total_steps, warmup_steps, cfg.min_lr_ratio)

    best_val = float("inf")
    history: list[dict] = []
    ckpt_path = os.path.join(cfg.ckpt_dir, f"{cfg.model}_best.pt")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        started = time.time()
        running = 0.0

        pbar = tqdm(
            bundle.train_loader,
            desc=f"{cfg.model} epoch {epoch:02d}/{cfg.epochs}",
            dynamic_ncols=True,
            mininterval=0.2,
            unit="batch",
        )
        for step, batch in enumerate(pbar, start=1):
            src = batch.src.to(device)
            tgt_in = batch.tgt_in.to(device)
            tgt_out = batch.tgt_out.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            running += loss.item()
            pbar.set_postfix(
                loss=f"{running / step:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
                refresh=False,
            )
        pbar.close()

        train_loss = running / max(steps_per_epoch, 1)
        val_loss = evaluate_loss(model, bundle.val_loader, criterion, device)

        bleu_text = ""
        bleu_score = None
        if cfg.eval_subset > 0:
            bleu = evaluate_bleu(
                model, bundle.val_set, bundle.tgt_vocab, cfg, device, cfg.eval_subset
            )
            bleu_score = bleu.score
            bleu_text = f" | {bleu}"

        elapsed = time.time() - started
        lr_now = scheduler.get_last_lr()[0]
        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            save_checkpoint(ckpt_path, model, cfg, bundle.src_vocab, bundle.tgt_vocab)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "bleu": bleu_score,
            "lr": lr_now,
            "seconds": elapsed,
        })
        tqdm.write(
            f"epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f} "
            f"| lr {lr_now:.2e}{bleu_text} | {elapsed:.1f}s"
            + (" *best" if is_best else "")
        )

    # 用最佳权重再做一次样例检查
    if os.path.exists(ckpt_path):
        best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_state["model_state"])

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    history_path = os.path.join(cfg.ckpt_dir, f"history_{cfg.model}.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"训练曲线数据: {history_path}")
    print(f"最佳验证 loss: {best_val:.4f} ({ckpt_path})")

    print_samples(model, bundle.val_set, bundle.src_vocab, bundle.tgt_vocab, cfg, device)
    return history
