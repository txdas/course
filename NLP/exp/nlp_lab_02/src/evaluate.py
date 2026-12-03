"""实验二：TF-IDF 基线 vs TextCNN 的测试集评估、指标对比图与混淆矩阵。"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import LABEL_NAMES, TextDataset, load_split, subsample
from .model import TextCNN
from .utils import (
    CKPT_DIR,
    FIG_DIR,
    LOG_DIR,
    ensure_dirs,
    get_device,
    save_json,
    setup_matplotlib,
)

MODEL_NAMES = {
    "tfidf_lr": "TF-IDF + LR",
    "tfidf_svm": "TF-IDF + LinearSVC",
    "textcnn": "TextCNN",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="实验二：评估基线模型与 TextCNN")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return p.parse_args()


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def per_class_rows(model_key: str, y_true, y_pred) -> list:
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return [
        {
            "model": model_key,
            "label": label,
            "label_name": LABEL_NAMES[label],
            "precision": round(float(p[i]), 6),
            "recall": round(float(r[i]), 6),
            "f1": round(float(f1[i]), 6),
            "support": int(support[i]),
        }
        for i, label in enumerate([0, 1])
    ]


def run_tfidf(train_df: pd.DataFrame, test_texts, model_key: str) -> tuple:
    """训练稀疏特征线性分类器，返回 (标签, 正类分数, 耗时)。"""
    texts = [" ".join(t) for t in train_df["tokens"]]
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\S+",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(texts)
    x_test = vectorizer.transform(test_texts)

    start = time.time()
    if model_key == "tfidf_lr":
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(x_train, train_df["label"])
        scores = clf.predict_proba(x_test)[:, 1]
        threshold = 0.5  # 概率阈值
    else:
        clf = LinearSVC(C=1.0, max_iter=5000)
        clf.fit(x_train, train_df["label"])
        scores = clf.decision_function(x_test)
        threshold = 0.0  # decision_function 以 0 为决策边界
    elapsed = time.time() - start
    preds = (np.asarray(scores) >= threshold).astype(int)
    return preds, np.asarray(scores, dtype=float), elapsed, x_train.shape[1]


def predict_textcnn(ckpt_path, df: pd.DataFrame, batch_size: int, device) -> tuple:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = TextCNN(
        vocab_size=len(ckpt["vocab"]),
        embed_dim=ckpt["embed_dim"],
        num_filters=ckpt["num_filters"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dataset = TextDataset(df["tokens"], df["label"], ckpt["vocab"], ckpt["max_len"])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for ids, _ in tqdm(loader, desc="TextCNN 推理", leave=False):
            logits = model(ids.to(device))
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    probs = np.array(probs)
    return (probs >= 0.5).astype(int), probs


def plot_loss_curve(history: pd.DataFrame, path):
    plt = setup_matplotlib()
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(history["epoch"], history["train_loss"], "o-", label="训练 Loss", color="#2b7bba")
    ax1.plot(history["epoch"], history["val_loss"], "s-", label="验证 Loss", color="#d1495b")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(
        history["epoch"], history["val_macro_f1"], "^--", label="验证 Macro-F1", color="#2e8b57"
    )
    ax2.set_ylabel("Macro-F1")

    best = history.loc[history["val_macro_f1"].idxmax()]
    ax1.axvline(best["epoch"], color="gray", linestyle=":", alpha=0.7)
    ax1.annotate(
        f"最佳 epoch={int(best['epoch'])}\nval_macro_f1={best['val_macro_f1']:.4f}",
        xy=(best["epoch"], best["val_loss"]),
        xytext=(-80, 60),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "gray"},
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=9)
    ax1.set_title("TextCNN 训练/验证 Loss 与验证 Macro-F1")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metric_comparison(summary: pd.DataFrame, path):
    plt = setup_matplotlib()
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    labels = ["Accuracy", "Macro-F1", "Weighted-F1"]
    x = np.arange(len(metrics))
    width = 0.8 / len(summary)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#7f8c8d", "#e67e22", "#2b7bba"]
    for i, (_, row) in enumerate(summary.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(x + i * width, values, width, label=row["model_name"], color=colors[i])
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.005,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x + width * (len(summary) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("分数")
    ax.set_title("多模型测试集指标对比")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, model_name: str, path):
    plt = setup_matplotlib()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    names = [LABEL_NAMES[0], LABEL_NAMES[1]]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({row_norm[i, j]:.1%})",
                ha="center",
                va="center",
                color="white" if row_norm[i, j] > 0.5 else "black",
                fontsize=11,
            )
    ax.set_title(f"混淆矩阵（{model_name}）")
    fig.colorbar(im, ax=ax, label="行归一化比例")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    device = get_device(args.device)
    suffix = "_smoke" if args.smoke else ""

    config_path = LOG_DIR / f"run_config{suffix}.json"
    if not config_path.exists():
        raise SystemExit(f"未找到 {config_path}，请先运行 python -m src.train{'' if not args.smoke else ' --smoke'}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    max_train = config["hyperparams"]["max_train"]
    seed = config["hyperparams"]["seed"]
    batch_size = config["hyperparams"]["batch_size"]

    train_df = subsample(load_split("train"), max_train, seed)
    test_df = subsample(load_split("test"), 120 if args.smoke else None, seed)
    y_true = test_df["label"].tolist()
    test_texts = [" ".join(t) for t in test_df["tokens"]]
    print(f"device={device} | 训练={len(train_df)} 测试={len(test_df)}")

    summary_rows, per_class = [], []
    predictions = {}

    for key in ("tfidf_lr", "tfidf_svm"):
        preds, scores, elapsed, n_features = run_tfidf(train_df, test_texts, key)
        metrics = compute_metrics(y_true, preds, scores)
        summary_rows.append(
            {
                "model": key,
                "model_name": MODEL_NAMES[key],
                "train_seconds": round(elapsed, 2),
                "n_features": n_features,
                **{k: round(v, 6) for k, v in metrics.items()},
            }
        )
        per_class.extend(per_class_rows(key, y_true, preds))
        predictions[key] = (preds, scores)
        print(f"{MODEL_NAMES[key]}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    ckpt_path = CKPT_DIR / f"textcnn{suffix}.pt"
    preds, scores = predict_textcnn(ckpt_path, test_df, batch_size, device)
    metrics = compute_metrics(y_true, preds, scores)
    summary_rows.append(
        {
            "model": "textcnn",
            "model_name": MODEL_NAMES["textcnn"],
            "train_seconds": config["total_seconds"],
            "n_features": None,
            **{k: round(v, 6) for k, v in metrics.items()},
        }
    )
    per_class.extend(per_class_rows("textcnn", y_true, preds))
    predictions["textcnn"] = (preds, scores)
    print(f"{MODEL_NAMES['textcnn']}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    summary = pd.DataFrame(summary_rows)
    summary.loc[summary["model"] == "textcnn", "n_features"] = config["data"]["vocab_size"]
    summary["n_features"] = summary["n_features"].astype(int)
    summary.to_csv(LOG_DIR / f"metrics_summary{suffix}.csv", index=False)
    pd.DataFrame(per_class).to_csv(LOG_DIR / f"per_class_metrics{suffix}.csv", index=False)

    best_row = summary.loc[summary["macro_f1"].idxmax()]
    best_key = best_row["model"]
    best_preds, best_scores = predictions[best_key]

    # Bad Case：最佳模型预测错误的样本
    errors = test_df.copy()
    errors["pred"] = best_preds
    errors["score_positive"] = np.round(best_scores, 4)
    errors = errors[errors["pred"] != errors["label"]].copy()
    errors["true_name"] = errors["label"].map(LABEL_NAMES)
    errors["pred_name"] = errors["pred"].map(LABEL_NAMES)
    errors["text_preview"] = errors["text"].str.slice(0, 120)
    errors[["text_preview", "true_name", "pred_name", "score_positive"]].to_csv(
        LOG_DIR / f"errors_best_model{suffix}.csv", index=False, encoding="utf-8-sig"
    )

    history = pd.read_csv(LOG_DIR / f"metrics_history{suffix}.csv")
    plot_loss_curve(history, FIG_DIR / f"loss_curve{suffix}.png")
    plot_metric_comparison(summary, FIG_DIR / f"metric_comparison{suffix}.png")
    plot_confusion(y_true, best_preds, best_row["model_name"], FIG_DIR / f"confusion_matrix{suffix}.png")

    save_json(
        {
            "best_model": best_key,
            "best_macro_f1": float(best_row["macro_f1"]),
            "test_size": len(test_df),
            "error_count": int(len(errors)),
            "models": summary.drop(columns=["model_name"]).to_dict(orient="records"),
        },
        LOG_DIR / f"evaluation{suffix}.json",
    )

    print("\n测试集指标汇总：")
    print(summary[["model_name", "accuracy", "macro_f1", "weighted_f1", "roc_auc"]].to_string(index=False))
    print(f"\n最佳模型={best_row['model_name']} Macro-F1={best_row['macro_f1']:.4f} 错误样本={len(errors)}")
    print(f"图表已保存到 {FIG_DIR}")


if __name__ == "__main__":
    main()
