"""实验三：BERT 微调序列标注（tqdm 监控、metrics_history.csv、最佳 checkpoint）。"""
import argparse
import sys
import time

import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .dataset import (
    LABEL2ID,
    NERDataset,
    make_collator,
    read_conll,
    split_sentences,
)
from .metrics import decode_to_chars, extract_spans, span_metrics
from .model import build_model
from .utils import (
    CKPT_DIR,
    DATA_DIR,
    LOG_DIR,
    MODEL_NAME,
    SEED,
    ensure_dirs,
    env_info,
    get_device,
    save_json,
    seed_everything,
)

DEFAULTS = {
    "epochs": 3,
    "batch_size": 16,
    "lr": 3e-5,
    "max_len": 128,
    "max_train": 3000,
    "max_val": 800,
    "warmup_ratio": 0.1,
    "patience": 2,
    "max_grad_norm": 1.0,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="实验三：BERT 微调 MSRA-NER")
    p.add_argument("--smoke", action="store_true", help="微型冒烟测试")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    for key, value in DEFAULTS.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    if args.smoke:
        explicit = {a.split("=")[0].lstrip("-") for a in sys.argv[1:] if a.startswith("--")}
        smoke_defaults = {
            "epochs": 2,
            "batch_size": 8,
            "lr": 1e-4,
            "max_train": 160,
            "max_val": 64,
        }
        for key, value in smoke_defaults.items():
            if key not in explicit:
                setattr(args, key, value)
    args.suffix = "_smoke" if args.smoke else ""
    return args


def run_validation(model, loader, dataset, device) -> tuple:
    """返回 (验证 loss, 实体级指标)。"""
    model.eval()
    total_loss, gold_sets, pred_sets = 0.0, [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            labels = batch["labels"]
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs, labels=labels.to(device))
            total_loss += outputs.loss.item() * len(labels)
            pred_ids = outputs.logits.argmax(-1).cpu().tolist()

            offset = batch_idx * loader.batch_size
            for row, ids in enumerate(pred_ids):
                idx = offset + row
                tags = decode_to_chars(dataset.word_ids[idx], ids, dataset.n_chars[idx])
                gold_sets.append(extract_spans(dataset.gold_tags[idx]))
                pred_sets.append(extract_spans(tags))

    metrics = span_metrics(gold_sets, pred_sets)["summary"]
    return total_loss / len(dataset), metrics


def main() -> None:
    args = parse_args()
    ensure_dirs()
    seed_everything(args.seed)
    device = get_device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_samples, val_samples = split_sentences(
        read_conll(DATA_DIR / "train.txt"), args.max_train, args.max_val, args.seed
    )
    train_dataset = NERDataset(train_samples, tokenizer, args.max_len)
    val_dataset = NERDataset(val_samples, tokenizer, args.max_len)
    collator = make_collator(tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator
    )

    model = build_model(MODEL_NAME).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * args.warmup_ratio)),
        num_training_steps=total_steps,
    )

    print(f"device={device} | train={len(train_dataset)} val={len(val_dataset)} | 模型={MODEL_NAME}")
    print(
        f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} max_len={args.max_len} "
        f"可训练参数={sum(p.numel() for p in model.parameters()):,}"
    )

    history_path = LOG_DIR / f"metrics_history{args.suffix}.csv"
    history_path.write_text(
        "epoch,train_loss,val_loss,val_precision,val_recall,val_micro_f1,val_macro_f1,lr,seconds\n",
        encoding="utf-8",
    )

    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for batch in pbar:
            labels = batch["labels"]
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs, labels=labels.to(device))

            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            running += loss.item() * len(labels)
            seen += len(labels)
            pbar.set_postfix(
                loss=f"{running / seen:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

        train_loss = running / seen
        val_loss, val_metrics = run_validation(model, val_loader, val_dataset, device)
        elapsed = time.time() - start
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_micro_f1": val_metrics["micro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": round(scheduler.get_last_lr()[0], 8),
            "seconds": round(elapsed, 2),
        }
        pd.DataFrame([row]).to_csv(history_path, mode="a", header=False, index=False)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} "
            f"micro_F1={val_metrics['micro_f1']:.4f} ({elapsed:.1f}s)"
        )

        if val_metrics["micro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_metrics["micro_f1"], epoch, 0
            ckpt_dir = CKPT_DIR / f"bert_ner{args.suffix}"
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"验证 Micro-F1 连续 {bad_epochs} 轮未提升，提前停止")
                break

    total_seconds = time.time() - start
    config = {
        "experiment": "lab03_bert_ner",
        "smoke": args.smoke,
        "env": env_info(device),
        "model_name": MODEL_NAME,
        "hyperparams": {
            k: getattr(args, k)
            for k in (
                "epochs",
                "batch_size",
                "lr",
                "max_len",
                "max_train",
                "max_val",
                "warmup_ratio",
                "patience",
                "max_grad_norm",
                "seed",
            )
        },
        "labels": LABEL2ID,
        "data": {"train_size": len(train_dataset), "val_size": len(val_dataset)},
        "best_epoch": best_epoch,
        "best_val_micro_f1": round(best_f1, 6),
        "total_seconds": round(total_seconds, 2),
        "checkpoint": str(CKPT_DIR / f"bert_ner{args.suffix}"),
    }
    save_json(config, LOG_DIR / f"run_config{args.suffix}.json")
    print(f"最佳 epoch={best_epoch} val_micro_f1={best_f1:.4f} 总耗时={total_seconds:.1f}s")


if __name__ == "__main__":
    main()
