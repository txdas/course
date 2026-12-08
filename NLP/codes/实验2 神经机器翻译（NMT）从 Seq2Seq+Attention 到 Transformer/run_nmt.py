"""命令行入口：

    python run_nmt.py train --model transformer --epochs 20
    python run_nmt.py translate --ckpt checkpoints/transformer_best.pt --text "i love you ."
    python run_nmt.py attention --ckpt checkpoints/seq2seq_best.pt --text "they made me really angry ."
"""

from __future__ import annotations

import argparse
import sys

from nmt_lab.checkpoint import load_checkpoint
from nmt_lab.config import Config
from nmt_lab.decode import translate
from nmt_lab.train import train
from nmt_lab.visualize import plot_attention


def build_parser() -> argparse.ArgumentParser:
    d = Config()  # 所有命令行默认值都来自 Config，避免两处维护
    parser = argparse.ArgumentParser(
        description="英中神经机器翻译（GRU+Attention / Transformer）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---------- train ----------
    p = sub.add_parser("train", help="训练模型", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", choices=["seq2seq", "transformer"], default=d.model)
    p.add_argument("--data", default=d.data, help="TSV 路径（英文\\t中文）")
    p.add_argument("--limit", type=int, default=d.limit, help="只读取前 N 行，0 表示全部")
    p.add_argument("--max-len", type=int, default=d.max_len)
    p.add_argument("--src-vocab-size", type=int, default=d.src_vocab_size)
    p.add_argument("--tgt-vocab-size", type=int, default=d.tgt_vocab_size)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--val-ratio", type=float, default=d.val_ratio)
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--grad-clip", type=float, default=d.grad_clip)
    p.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    p.add_argument("--min-lr-ratio", type=float, default=d.min_lr_ratio)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device, help="auto / cpu / cuda / mps")
    p.add_argument("--hidden-size", type=int, default=d.hidden_size, help="GRU 隐层维度")
    p.add_argument("--d-model", type=int, default=d.d_model)
    p.add_argument("--nhead", type=int, default=d.nhead)
    p.add_argument("--enc-layers", type=int, default=d.enc_layers)
    p.add_argument("--dec-layers", type=int, default=d.dec_layers)
    p.add_argument("--dim-feedforward", type=int, default=d.dim_feedforward)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--eval-subset", type=int, default=d.eval_subset, help="验证 BLEU 句数，0 跳过")
    p.add_argument("--ckpt-dir", default=d.ckpt_dir)

    # ---------- translate ----------
    p = sub.add_parser("translate", help="翻译英文句子", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--text", help="单句；省略则从 stdin 逐行读取")
    p.add_argument("--device", default="auto")
    p.add_argument("--show-attention", action="store_true", help="额外打印注意力形状")

    # ---------- attention ----------
    p = sub.add_parser("attention", help="画注意力热图（GRU 或 Transformer）", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--out", default="attention.png")
    p.add_argument("--device", default="auto")

    return parser


def cmd_train(args: argparse.Namespace) -> None:
    values = {k: v for k, v in vars(args).items() if k != "command"}
    train(Config(**values))


def cmd_translate(args: argparse.Namespace) -> None:
    model, cfg, src_vocab, tgt_vocab, device = load_checkpoint(args.ckpt, args.device)

    if args.text:
        lines = [args.text]
    else:
        lines = [line.strip() for line in sys.stdin if line.strip()]

    for line in lines:
        src_tokens, hyp_tokens, attn = translate(
            model, line, src_vocab, tgt_vocab, cfg, device
        )
        print(f"> {line}")
        print(f"< {' '.join(hyp_tokens) if hyp_tokens else '<empty>'}")
        if args.show_attention and attn is not None:
            print(f"  attention: {tuple(attn.shape)}")


def cmd_attention(args: argparse.Namespace) -> None:
    model, cfg, src_vocab, tgt_vocab, device = load_checkpoint(args.ckpt, args.device)

    src_tokens, hyp_tokens, attn = translate(
        model, args.text, src_vocab, tgt_vocab, cfg, device, capture_attention=True
    )
    if attn is None:
        raise SystemExit(f"模型 {cfg.model} 没有返回注意力权重")

    print(f"model  = {cfg.model}")
    print(f"input  = {' '.join(src_tokens)}")
    print(f"output = {' '.join(hyp_tokens)}")
    if cfg.model == "transformer":
        print(f"attention = 最后一层解码器交叉注意力（{cfg.nhead} 个 head 的平均），"
              f"形状 {tuple(attn.shape)}")
    plot_attention(src_tokens, hyp_tokens, attn, out_path=args.out)


def main() -> None:
    args = build_parser().parse_args()
    {"train": cmd_train, "translate": cmd_translate, "attention": cmd_attention}[args.command](args)


if __name__ == "__main__":
    main()
