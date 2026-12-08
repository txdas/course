"""实验四：Seq2Seq + Attention 英中翻译训练（tqdm、metrics_history.csv、checkpoint）。"""
import argparse
import sys
import time

import pandas as pd
import sacrebleu
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import (
    BOS,
    EOS,
    PAD,
    TranslationDataset,
    build_vocab,
    collate_batch,
    load_pairs,
    split_by_src,
)
from .model import Seq2Seq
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
    "epochs": 12,
    "batch_size": 64,
    "lr": 1e-3,
    "emb_dim": 256,
    "hid_dim": 512,
    "dropout": 0.2,
    "max_pairs": 15000,
    "max_len": 32,
    "patience": 3,
    "tf_start": 1.0,
    "tf_end": 0.4,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="实验四：Seq2Seq 英中机器翻译")
    p.add_argument("--smoke", action="store_true", help="微型冒烟测试")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--emb-dim", type=int, default=None)
    p.add_argument("--hid-dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    for key, value in DEFAULTS.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    if args.smoke:
        explicit = {a.split("=")[0].lstrip("-") for a in sys.argv[1:] if a.startswith("--")}
        for key, value in {"epochs": 2, "batch_size": 32, "max_pairs": 500}.items():
            if key not in explicit:
                setattr(args, key, value)
    args.suffix = "_smoke" if args.smoke else ""
    return args


def ids_to_text(ids, id2token, ignore=(PAD, BOS, EOS)) -> str:
    return "".join(id2token.get(int(i), "") for i in ids if int(i) not in ignore)


def run_validation(model, loader, device, refs: list, id2char: dict, max_len: int) -> tuple:
    """返回 (验证 loss, 语料 BLEU)。"""
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    total_loss, n_samples = 0.0, 0
    hyps = []
    with torch.no_grad():
        for src, src_len, tgt, _ in loader:
            src, src_len, tgt = src.to(device), src_len.to(device), tgt.to(device)
            logits = model(src, src_len, tgt, teacher_forcing_ratio=1.0)
            loss = criterion(
                logits[:, 1:].reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)
            )
            total_loss += loss.item() * src.size(0)
            n_samples += src.size(0)

            for ids in model.translate(src, src_len, max_len):
                hyps.append(ids_to_text(ids, id2char, ignore=(PAD, EOS)))
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="zh").score
    return total_loss / n_samples, bleu


def main() -> None:
    args = parse_args()
    ensure_dirs()
    seed_everything(args.seed)
    device = get_device(args.device)

    pairs = load_pairs(args.max_pairs, args.max_len, args.max_len, args.seed)
    train_pairs, val_pairs, _ = split_by_src(pairs, args.seed)
    src_vocab = build_vocab([s for s, _ in train_pairs])
    tgt_vocab = build_vocab([t for _, t in train_pairs])

    train_loader = DataLoader(
        TranslationDataset(train_pairs, src_vocab, tgt_vocab),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        TranslationDataset(val_pairs, src_vocab, tgt_vocab),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    val_refs = ["".join(tgt) for _, tgt in val_pairs]
    id2char = {i: tok for tok, i in tgt_vocab.items()}

    model = Seq2Seq(
        len(src_vocab), len(tgt_vocab), args.emb_dim, args.hid_dim, args.dropout
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    print(f"device={device} | train={len(train_pairs)} val={len(val_pairs)}")
    print(
        f"src_vocab={len(src_vocab)} tgt_vocab={len(tgt_vocab)} "
        f"参数={sum(p.numel() for p in model.parameters()):,}"
    )
    print(
        f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
        f"max_len={args.max_len} teacher_forcing={args.tf_start}->{args.tf_end}"
    )

    history_path = LOG_DIR / f"metrics_history{args.suffix}.csv"
    history_path.write_text(
        "epoch,train_loss,val_loss,val_bleu,tf_ratio,seconds\n", encoding="utf-8"
    )

    best_bleu, best_epoch, bad_epochs = -1.0, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tf_ratio = max(
            args.tf_end,
            args.tf_start - (args.tf_start - args.tf_end) * (epoch - 1) / max(1, args.epochs - 1),
        )
        model.train()
        running, seen = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for src, src_len, tgt, _ in pbar:
            src, src_len, tgt = src.to(device), src_len.to(device), tgt.to(device)
            logits = model(src, src_len, tgt, teacher_forcing_ratio=tf_ratio)
            loss = criterion(logits[:, 1:].reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += loss.item() * src.size(0)
            seen += src.size(0)
            pbar.set_postfix(loss=f"{running / seen:.4f}", tf=f"{tf_ratio:.2f}")

        train_loss = running / seen
        val_loss, val_bleu = run_validation(
            model, val_loader, device, val_refs, id2char, args.max_len
        )
        elapsed = time.time() - start
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_bleu": round(val_bleu, 4),
            "tf_ratio": round(tf_ratio, 4),
            "seconds": round(elapsed, 2),
        }
        pd.DataFrame([row]).to_csv(history_path, mode="a", header=False, index=False)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"BLEU={val_bleu:.2f} tf={tf_ratio:.2f} ({elapsed:.1f}s)"
        )

        if val_bleu > best_bleu:
            best_bleu, best_epoch, bad_epochs = val_bleu, epoch, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "src_vocab": src_vocab,
                    "tgt_vocab": tgt_vocab,
                    "config": {
                        "emb_dim": args.emb_dim,
                        "hid_dim": args.hid_dim,
                        "dropout": args.dropout,
                        "max_len": args.max_len,
                    },
                },
                CKPT_DIR / f"seq2seq{args.suffix}.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"验证 BLEU 连续 {bad_epochs} 轮未提升，提前停止")
                break

    total_seconds = time.time() - start
    config = {
        "experiment": "lab04_seq2seq_mt",
        "smoke": args.smoke,
        "env": env_info(device),
        "hyperparams": {
            k: getattr(args, k)
            for k in (
                "epochs",
                "batch_size",
                "lr",
                "emb_dim",
                "hid_dim",
                "dropout",
                "max_pairs",
                "max_len",
                "patience",
                "tf_start",
                "tf_end",
                "seed",
            )
        },
        "data": {
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "src_vocab": len(src_vocab),
            "tgt_vocab": len(tgt_vocab),
        },
        "best_epoch": best_epoch,
        "best_val_bleu": round(best_bleu, 4),
        "total_seconds": round(total_seconds, 2),
        "checkpoint": str(CKPT_DIR / f"seq2seq{args.suffix}.pt"),
    }
    save_json(config, LOG_DIR / f"run_config{args.suffix}.json")
    print(f"最佳 epoch={best_epoch} val_BLEU={best_bleu:.2f} 总耗时={total_seconds:.1f}s")


if __name__ == "__main__":
    main()
