"""实验二：TextCNN 情感分类训练（tqdm 监控、metrics_history.csv、checkpoint 保存）。"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import Adam
from tqdm import tqdm

from .dataset import build_vocab, load_split, make_loader, subsample
from .model import TextCNN
from .utils import (
    CKPT_DIR,
    LOG_DIR,
    SEED,
    ensure_dirs,
    env_info,
    get_device,
    save_json,
    seed_everything,
)

DEFAULTS = {
    "epochs": 8,
    "batch_size": 64,
    "lr": 1e-3,
    "max_len": 128,
    "max_train": 6000,
    "max_val": None,
    "embed_dim": 128,
    "num_filters": 100,
    "dropout": 0.5,
    "patience": 3,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="实验二：TextCNN 情感分类训练")
    p.add_argument("--smoke", action="store_true", help="微型冒烟测试")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--max-train", type=int, default=None, help="训练集分层抽样条数")
    p.add_argument("--max-val", type=int, default=None, help="验证集抽样条数")
    p.add_argument("--patience", type=int, default=None, help="验证 Macro-F1 无提升的容忍轮数")
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--num-filters", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    for key, value in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.smoke:
        args.epochs, args.batch_size, args.max_len = 2, 32, 64
        args.max_train, args.max_val, args.patience = 240, 120, 2
    args.suffix = "_smoke" if args.smoke else ""
    return args


def evaluate(model, loader, criterion, device) -> tuple:
    """返回 (指标字典, 预测标签, 正类概率)。"""
    model.eval()
    losses, golds, probs = [], [], []
    with torch.no_grad():
        for ids, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            logits = model(ids)
            losses.append(criterion(logits, labels).item() * len(labels))
            golds.extend(labels.cpu().tolist())
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    preds = [int(p >= 0.5) for p in probs]
    metrics = {
        "loss": sum(losses) / len(golds),
        "accuracy": accuracy_score(golds, preds),
        "macro_f1": f1_score(golds, preds, average="macro"),
    }
    return metrics, preds, probs


def main() -> None:
    args = parse_args()
    ensure_dirs()
    seed_everything(args.seed)
    device = get_device(args.device)

    train_df = subsample(load_split("train"), args.max_train, args.seed)
    val_df = subsample(load_split("validation"), args.max_val, args.seed)
    vocab = build_vocab(train_df["tokens"])
    train_loader = make_loader(
        train_df, vocab, args.max_len, args.batch_size, shuffle=True
    )
    val_loader = make_loader(val_df, vocab, args.max_len, args.batch_size, shuffle=False)

    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        num_filters=args.num_filters,
        dropout=args.dropout,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    print(f"device={device} | train={len(train_df)} val={len(val_df)} | vocab={len(vocab)}")
    print(
        f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
        f"max_len={args.max_len} 可训练参数={sum(p.numel() for p in model.parameters()):,}"
    )

    history_path = LOG_DIR / f"metrics_history{args.suffix}.csv"
    history_path.write_text(
        "epoch,step,train_loss,val_loss,val_accuracy,val_macro_f1,lr,seconds\n",
        encoding="utf-8",
    )

    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for step, (ids, labels) in enumerate(pbar, start=1):
            ids, labels = ids.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running += loss.item() * len(labels)
            seen += len(labels)
            pbar.set_postfix(loss=f"{running / seen:.4f}", lr=f"{args.lr:.1e}")

        train_loss = running / seen
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - start
        row = {
            "epoch": epoch,
            "step": len(train_loader),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "lr": args.lr,
            "seconds": round(elapsed, 2),
        }
        pd.DataFrame([row]).to_csv(history_path, mode="a", header=False, index=False)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"({elapsed:.1f}s)"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_metrics["macro_f1"], epoch, 0
            ckpt_path = CKPT_DIR / f"textcnn{args.suffix}.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "max_len": args.max_len,
                    "embed_dim": args.embed_dim,
                    "num_filters": args.num_filters,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"验证 Macro-F1 连续 {bad_epochs} 轮未提升，提前停止")
                break

    total_seconds = time.time() - start
    config = {
        "experiment": "lab02_textcnn",
        "smoke": args.smoke,
        "env": env_info(device),
        "hyperparams": {
            k: getattr(args, k)
            for k in (
                "epochs",
                "batch_size",
                "lr",
                "max_len",
                "max_train",
                "max_val",
                "embed_dim",
                "num_filters",
                "dropout",
                "patience",
                "seed",
            )
        },
        "data": {
            "train_size": len(train_df),
            "val_size": len(val_df),
            "vocab_size": len(vocab),
        },
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 6),
        "total_seconds": round(total_seconds, 2),
        "checkpoint": str(CKPT_DIR / f"textcnn{args.suffix}.pt"),
    }
    save_json(config, LOG_DIR / f"run_config{args.suffix}.json")
    print(f"最佳 epoch={best_epoch} val_macro_f1={best_f1:.4f} 总耗时={total_seconds:.1f}s")


if __name__ == "__main__":
    main()
