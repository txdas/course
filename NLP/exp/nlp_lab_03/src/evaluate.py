"""实验三：测试集实体级评估、分类别 F1、错误类型归因与可视化。"""
import argparse
import json
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from .dataset import ENTITY_TYPES, NERDataset, make_collator, read_conll
from .metrics import attribute_errors, decode_to_chars, extract_spans, span_metrics
from .model import build_model
from .utils import (
    DATA_DIR,
    FIG_DIR,
    LOG_DIR,
    ensure_dirs,
    get_device,
    save_json,
    setup_matplotlib,
)

ERROR_ORDER = ["漏检 FN", "误检 FP", "边界偏移", "类型混淆"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="实验三：MSRA-NER 测试集评估")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return p.parse_args()


def predict_tags(model, loader, dataset, device) -> list:
    """返回每条句子的字符级预测标签序列。"""
    preds_all = []
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="推理", leave=False)):
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            pred_ids = model(**inputs).logits.argmax(-1).cpu().tolist()
            offset = batch_idx * loader.batch_size
            for row, ids in enumerate(pred_ids):
                idx = offset + row
                preds_all.append(
                    decode_to_chars(dataset.word_ids[idx], ids, dataset.n_chars[idx])
                )
    return preds_all


def format_spans(spans: set, chars: list) -> str:
    if not spans:
        return "-"
    ordered = sorted(spans)
    return "; ".join(f"{t}:{''.join(chars[s:e])}" for s, e, t in ordered)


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
    ax2.plot(
        history["epoch"], history["val_micro_f1"], "^--", label="验证 Micro-F1", color="#2e8b57"
    )
    ax2.set_ylabel("实体级 Micro-F1")

    best = history.loc[history["val_micro_f1"].idxmax()]
    ax1.axvline(best["epoch"], color="gray", linestyle=":", alpha=0.7)
    ax1.annotate(
        f"最佳 epoch={int(best['epoch'])}\nmicro_F1={best['val_micro_f1']:.4f}",
        xy=(best["epoch"], best["val_loss"]),
        xytext=(-85, 55),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "gray"},
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)
    ax1.set_title("BERT-NER 训练/验证 Loss 与实体级 Micro-F1")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_entity_f1(per_type: pd.DataFrame, path):
    plt = setup_matplotlib()
    metrics = ["precision", "recall", "f1"]
    labels = ["Precision", "Recall", "F1"]
    x = range(len(per_type))
    width = 0.26

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#7f8c8d", "#e67e22", "#2b7bba"]
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = per_type[metric].tolist()
        bars = ax.bar([p + i * width for p in x], values, width, label=label, color=colors[i])
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.01,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks([p + width for p in x])
    ax.set_xticklabels([f"{t}（{s}）" for t, s in zip(per_type["type"], per_type["support"])])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.set_title("各实体类别 P / R / F1（括号内为测试集实体数）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_types(error_counts: pd.DataFrame, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    values = error_counts["count"].tolist()
    total = sum(values)
    bars = ax.bar(error_counts["error_type"], values, color=["#c0392b", "#e67e22", "#8e44ad", "#2c3e50"])
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.02,
            f"{value}\n({value / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("错误实体数")
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_title(f"实体预测错误类型分布（共 {total} 个错误实体）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    device = get_device(args.device)
    suffix = "_smoke" if args.smoke else ""

    config = json.loads((LOG_DIR / f"run_config{suffix}.json").read_text(encoding="utf-8"))
    ckpt_dir = config["checkpoint"]
    max_len = config["hyperparams"]["max_len"]
    batch_size = config["hyperparams"]["batch_size"] * 2
    seed = config["hyperparams"]["seed"]

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    test_samples = read_conll(DATA_DIR / "test.txt")
    if args.smoke:
        test_samples = test_samples[(len(test_samples) // 2 - 32) : (len(test_samples) // 2 + 32)]

    test_dataset = NERDataset(test_samples, tokenizer, max_len)
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collator(tokenizer),
    )
    model = build_model(ckpt_dir).to(device)
    print(f"device={device} | 测试句数={len(test_dataset)} | checkpoint={ckpt_dir}")

    pred_tags = predict_tags(model, loader, test_dataset, device)
    gold_tags = test_dataset.gold_tags
    gold_sets = [extract_spans(t) for t in gold_tags]
    pred_sets = [extract_spans(t) for t in pred_tags]

    result = span_metrics(gold_sets, pred_sets)
    summary = result["summary"]
    per_type = pd.DataFrame(result["per_type"].values())

    counts = Counter()
    error_rows = []
    for sample, pred, gold, gold_set, pred_set in zip(
        test_samples, pred_tags, gold_tags, gold_sets, pred_sets
    ):
        if gold_set == pred_set:
            continue
        local = attribute_errors([gold_set], [pred_set])
        counts.update(local)
        error_rows.append(
            {
                "text": "".join(sample["chars"])[:150],
                "gold_entities": format_spans(gold_set, sample["chars"]),
                "pred_entities": format_spans(pred_set, sample["chars"]),
                "error_types": "、".join(k for k in ERROR_ORDER if local[k] > 0),
            }
        )

    error_counts = pd.DataFrame(
        [{"error_type": k, "count": counts.get(k, 0)} for k in ERROR_ORDER]
    )
    total_errors = int(error_counts["count"].sum())

    pd.DataFrame([{"level": "micro", **{k: summary[k] for k in
                  ("precision", "recall", "micro_f1", "macro_f1", "tp", "n_gold", "n_pred")}}]).to_csv(
        LOG_DIR / f"metrics_summary{suffix}.csv", index=False
    )
    per_type.to_csv(LOG_DIR / f"per_type_metrics{suffix}.csv", index=False)
    error_counts.to_csv(LOG_DIR / f"error_types{suffix}.csv", index=False)
    pd.DataFrame(error_rows).to_csv(
        LOG_DIR / f"errors_samples{suffix}.csv", index=False, encoding="utf-8-sig"
    )

    history = pd.read_csv(LOG_DIR / f"metrics_history{suffix}.csv")
    plot_loss_curve(history, FIG_DIR / f"loss_curve{suffix}.png")
    plot_entity_f1(per_type, FIG_DIR / f"entity_f1{suffix}.png")
    plot_error_types(error_counts, FIG_DIR / f"error_types{suffix}.png")

    save_json(
        {
            "test_size": len(test_dataset),
            "summary": summary,
            "per_type": result["per_type"],
            "error_counts": dict(counts),
            "total_errors": total_errors,
            "error_sentences": len(error_rows),
        },
        LOG_DIR / f"evaluation{suffix}.json",
    )

    print("\n测试集实体级指标（strict span）：")
    print(
        f"  P={summary['precision']:.4f} R={summary['recall']:.4f} "
        f"Micro-F1={summary['micro_f1']:.4f} Macro-F1={summary['macro_f1']:.4f}"
    )
    print(per_type[["type", "precision", "recall", "f1", "support"]].to_string(index=False))
    print("\n错误类型分布：")
    print(error_counts.to_string(index=False))
    print(f"错误句子数={len(error_rows)} 图表已保存到 {FIG_DIR}")


if __name__ == "__main__":
    main()
