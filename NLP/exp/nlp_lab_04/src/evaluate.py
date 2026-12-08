"""实验四：测试集翻译、BLEU/chrF 评估、句级得分与长度关系可视化。"""
import argparse
import json

import numpy as np
import pandas as pd
import sacrebleu
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import EOS, PAD, TranslationDataset, collate_batch, load_pairs, split_by_src
from .model import Seq2Seq
from .utils import (
    CKPT_DIR,
    FIG_DIR,
    LOG_DIR,
    ensure_dirs,
    get_device,
    save_json,
    setup_matplotlib,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="实验四：Seq2Seq 翻译评估")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return p.parse_args()


def ids_to_text(ids, id2token) -> str:
    return "".join(id2token.get(int(i), "") for i in ids if int(i) not in (PAD, EOS))


def plot_loss_curve(history: pd.DataFrame, path):
    plt = setup_matplotlib()
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(history["epoch"], history["train_loss"], "o-", label="训练 Loss", color="#2b7bba")
    ax1.plot(history["epoch"], history["val_loss"], "s-", label="验证 Loss", color="#d1495b")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_xticks(history["epoch"].tolist())
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["val_bleu"], "^--", label="验证 BLEU", color="#2e8b57")
    ax2.set_ylabel("验证集 BLEU")

    best = history.loc[history["val_bleu"].idxmax()]
    ax1.axvline(best["epoch"], color="gray", linestyle=":", alpha=0.7)
    ax1.annotate(
        f"最佳 epoch={int(best['epoch'])}\nBLEU={best['val_bleu']:.2f}",
        xy=(best["epoch"], best["val_loss"]),
        xytext=(-80, 50),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "gray"},
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)
    ax1.set_title("Seq2Seq 训练/验证 Loss 与验证集 BLEU")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sentence_bleu(scores: np.ndarray, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(scores, bins=20, range=(0, 100), color="#2b7bba", edgecolor="white")
    ax.axvline(scores.mean(), color="#d1495b", linestyle="--", label=f"均值 {scores.mean():.2f}")
    ax.axvline(
        np.median(scores), color="#e67e22", linestyle=":", label=f"中位数 {np.median(scores):.2f}"
    )
    zero_rate = (scores == 0).mean() * 100
    ax.set_xlabel("句级 BLEU")
    ax.set_ylabel("句子数")
    ax.set_title(f"测试集句级 BLEU 分布（零分率 {zero_rate:.1f}%）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_length_vs_bleu(lengths: np.ndarray, scores: np.ndarray, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(lengths, scores, s=12, alpha=0.35, color="#2b7bba", label="句子")

    bin_edges = np.arange(0, lengths.max() + 3, 2)
    centers, means = [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (lengths >= lo) & (lengths < hi)
        if mask.sum() >= 10:
            centers.append((lo + hi) / 2)
            means.append(scores[mask].mean())
    ax.plot(centers, means, "o-", color="#d1495b", linewidth=2, label="分箱均值")

    ax.set_xlabel("源句长度（英文词数）")
    ax.set_ylabel("句级 BLEU")
    ax.set_title("源句长度与翻译质量")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    device = get_device(args.device)
    suffix = "_smoke" if args.smoke else ""

    config = json.loads((LOG_DIR / f"run_config{suffix}.json").read_text(encoding="utf-8"))
    hp = config["hyperparams"]
    max_len, seed, max_pairs = hp["max_len"], hp["seed"], hp["max_pairs"]

    ckpt = torch.load(CKPT_DIR / f"seq2seq{suffix}.pt", map_location=device, weights_only=False)
    src_vocab, tgt_vocab = ckpt["src_vocab"], ckpt["tgt_vocab"]
    id2char = {i: tok for tok, i in tgt_vocab.items()}

    pairs = load_pairs(max_pairs, max_len, max_len, seed)
    _, _, test_pairs = split_by_src(pairs, seed)
    loader = DataLoader(
        TranslationDataset(test_pairs, src_vocab, tgt_vocab),
        batch_size=hp["batch_size"],
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = Seq2Seq(
        len(src_vocab),
        len(tgt_vocab),
        ckpt["config"]["emb_dim"],
        ckpt["config"]["hid_dim"],
        ckpt["config"]["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"device={device} | 测试句数={len(test_pairs)} | max_pairs={max_pairs}")

    hyps = []
    with torch.no_grad():
        for src, src_len, _, _ in tqdm(loader, desc="翻译", leave=False):
            for ids in model.translate(src.to(device), src_len.to(device), max_len):
                hyps.append(ids_to_text(ids, id2char))

    refs = ["".join(tgt) for _, tgt in test_pairs]
    corpus_bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="zh").score
    corpus_chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    sentence_scorer = sacrebleu.BLEU(effective_order=True, tokenize="zh")
    sentence_bleu = np.array(
        [sentence_scorer.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]
    )
    lengths = np.array([len(src) for src, _ in test_pairs])

    translations = pd.DataFrame(
        {
            "source": [" ".join(s) for s, _ in test_pairs],
            "reference": refs,
            "hypothesis": hyps,
            "sentence_bleu": np.round(sentence_bleu, 2),
            "src_len": lengths,
        }
    )
    translations.to_csv(
        LOG_DIR / f"translations{suffix}.csv", index=False, encoding="utf-8-sig"
    )

    history = pd.read_csv(LOG_DIR / f"metrics_history{suffix}.csv")
    plot_loss_curve(history, FIG_DIR / f"loss_curve{suffix}.png")
    plot_sentence_bleu(sentence_bleu, FIG_DIR / f"sentence_bleu_hist{suffix}.png")
    plot_length_vs_bleu(lengths, sentence_bleu, FIG_DIR / f"length_vs_bleu{suffix}.png")

    summary = {
        "test_size": len(test_pairs),
        "corpus_bleu": round(corpus_bleu, 4),
        "corpus_chrf": round(corpus_chrf, 4),
        "sentence_bleu_mean": round(float(sentence_bleu.mean()), 4),
        "sentence_bleu_median": round(float(np.median(sentence_bleu)), 4),
        "zero_bleu_rate": round(float((sentence_bleu == 0).mean()), 4),
        "exact_match_rate": round(float(np.mean([h == r for h, r in zip(hyps, refs)])), 4),
        "length_bleu": {
            "short(<=6)": round(float(sentence_bleu[lengths <= 6].mean()), 4),
            "medium(7-12)": round(float(sentence_bleu[(lengths >= 7) & (lengths <= 12)].mean()), 4),
            "long(>12)": round(float(sentence_bleu[lengths > 12].mean()), 4),
        },
    }
    save_json(summary, LOG_DIR / f"evaluation{suffix}.json")

    print("\n测试集翻译指标：")
    print(
        f"  Corpus BLEU={corpus_bleu:.2f}  chrF={corpus_chrf:.2f}  "
        f"句级 BLEU 均值={sentence_bleu.mean():.2f} 零分率={(sentence_bleu == 0).mean():.1%}"
    )
    print("  按源句长度：" + "  ".join(f"{k}={v:.2f}" for k, v in summary["length_bleu"].items()))
    print("\n翻译示例：")
    for i in range(min(8, len(translations))):
        row = translations.iloc[i]
        print(f"  src: {row['source']}\n  ref: {row['reference']}\n  hyp: {row['hypothesis']}\n")
    print(f"结果已保存到 {LOG_DIR} 与 {FIG_DIR}")


if __name__ == "__main__":
    main()
