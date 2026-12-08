"""实验一：腾讯预训练词向量的检索、类比评估与二维语义空间可视化。"""
import argparse
import warnings

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from matplotlib import colormaps
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .model import load_tencent
from .utils import (
    FIG_DIR,
    LOG_DIR,
    SEED,
    TENCENT_PATH,
    ensure_dirs,
    env_info,
    save_json,
    seed_everything,
    setup_matplotlib,
)
from .wordlists import ANALOGY_RELATIONS, ANALOGY_TRIPLES, CATEGORIES, QUERY_WORDS

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------- 指标计算 -----------------------------
def retrieval_metrics(
    kv: KeyedVectors, categories: dict, k: int = 5, n_query: int = 5
) -> tuple[dict, pd.DataFrame]:
    """以语义类别作为相关词集合，计算 Hit@K / Recall@K。

    - Hit@K：Top-K 近邻中至少有一个同类词，记为 1；
    - Recall@K：Top-K 命中的同类词数 / min(K, 类别内其他词数)。
    """
    rows = []
    all_hits, all_recalls = [], []
    for cat, words in categories.items():
        cat_set = {w for w in words if w in kv.key_to_index}
        queries = [w for w in words if w in kv.key_to_index][:n_query]
        hit_scores, recall_scores = [], []
        for query in queries:
            topn = min(k, max(1, len(kv) - 1))
            neighbors = [w for w, _ in kv.most_similar(query, topn=topn)]
            hits = sum(1 for w in neighbors if w in cat_set and w != query)
            denom = max(1, min(k, len(cat_set) - 1))
            hit_scores.append(float(hits > 0))
            recall_scores.append(hits / denom)
        if hit_scores:
            rows.append(
                {
                    "category": cat,
                    "queries": len(queries),
                    "category_size_in_vocab": len(cat_set),
                    "hit_at_k": round(float(np.mean(hit_scores)), 4),
                    "recall_at_k": round(float(np.mean(recall_scores)), 4),
                }
            )
            all_hits.extend(hit_scores)
            all_recalls.extend(recall_scores)
    summary = {
        "retrieval_coverage": round(
            sum(r["queries"] for r in rows) / (len(categories) * n_query), 4
        ),
        "hit_at_k": round(float(np.mean(all_hits)), 4) if all_hits else float("nan"),
        "recall_at_k": round(float(np.mean(all_recalls)), 4) if all_recalls else float("nan"),
    }
    return summary, pd.DataFrame(rows)


def analogy_metrics(kv: KeyedVectors, topn: int = 3) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """语义类比测试：b - a + c ≈ expected，统计 Top-1 / Top-3 命中率。"""
    rows = []
    for (a, b, c, expected), relation in zip(ANALOGY_TRIPLES, ANALOGY_RELATIONS):
        missing = [w for w in (a, b, c, expected) if w not in kv.key_to_index]
        if missing:
            rows.append(
                {
                    "relation": relation,
                    "a": a,
                    "b": b,
                    "c": c,
                    "expected": expected,
                    "predicted_top1": None,
                    "predicted_top3": "",
                    "rank": None,
                    "hit@1": 0,
                    "hit@3": 0,
                    "status": "OOV:" + "|".join(missing),
                }
            )
            continue
        preds = [w for w, _ in kv.most_similar(positive=[b, c], negative=[a], topn=topn)]
        rank = preds.index(expected) + 1 if expected in preds else None
        rows.append(
            {
                "relation": relation,
                "a": a,
                "b": b,
                "c": c,
                "expected": expected,
                "predicted_top1": preds[0] if preds else None,
                "predicted_top3": " / ".join(preds[:topn]),
                "rank": rank,
                "hit@1": int(rank == 1),
                "hit@3": int(rank is not None and rank <= 3),
                "status": "ok",
            }
        )
    df = pd.DataFrame(rows)
    valid = df[df["status"] == "ok"]
    summary = {
        "analogy_coverage": round(len(valid) / len(df), 4),
        "analogy_top1": round(float(valid["hit@1"].mean()), 4) if len(valid) else float("nan"),
        "analogy_top3": round(float(valid["hit@3"].mean()), 4) if len(valid) else float("nan"),
    }
    by_relation = (
        valid.groupby("relation", sort=False)[["hit@1", "hit@3"]]
        .mean()
        .reset_index()
        .round(4)
        if len(valid)
        else pd.DataFrame(columns=["relation", "hit@1", "hit@3"])
    )
    return summary, df, by_relation


def cluster_similarity(kv: KeyedVectors, categories: dict) -> tuple[dict, pd.DataFrame]:
    """各类别内部词对平均余弦相似度。"""
    rows = []
    for cat, words in categories.items():
        vecs = np.array([kv[w] for w in words if w in kv.key_to_index])
        if len(vecs) < 2:
            continue
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        sim = vecs @ vecs.T
        n = len(vecs)
        mean_cos = float((sim.sum() - np.trace(sim)) / (n * (n - 1)))
        rows.append(
            {
                "category": cat,
                "words_in_vocab": n,
                "mean_pairwise_cosine": round(mean_cos, 4),
            }
        )
    df = pd.DataFrame(rows)
    overall = round(float(df["mean_pairwise_cosine"].mean()), 4) if len(df) else float("nan")
    return {"cluster_cosine": overall}, df


def similarity_examples(kv: KeyedVectors, topn: int = 5) -> pd.DataFrame:
    rows = []
    for query in QUERY_WORDS:
        if query not in kv.key_to_index:
            continue
        for rank, (word, score) in enumerate(kv.most_similar(query, topn=topn), start=1):
            rows.append(
                {"query": query, "rank": rank, "neighbor": word, "cosine": round(float(score), 4)}
            )
    return pd.DataFrame(rows)


# ----------------------------- 可视化 -----------------------------
def _collect_vectors(kv: KeyedVectors, categories: dict):
    words, labels, vectors = [], [], []
    for cat, cat_words in categories.items():
        for word in cat_words:
            if word in kv.key_to_index:
                words.append(word)
                labels.append(cat)
                vectors.append(kv[word])
    return words, labels, np.array(vectors)


def _scatter(coords, words, labels, ax, title):
    cmap = colormaps["tab20"]
    cats = list(dict.fromkeys(labels))
    for i, cat in enumerate(cats):
        idx = [j for j, label in enumerate(labels) if label == cat]
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=48,
            color=cmap(i % 20),
            label=cat,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )
        for j in idx:
            ax.annotate(
                words[j],
                (coords[j, 0], coords[j, 1]),
                fontsize=7.5,
                xytext=(2, 2),
                textcoords="offset points",
            )
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.grid(alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)


def _reduce(vectors: np.ndarray, method: str) -> np.ndarray:
    if method == "pca":
        return PCA(n_components=2, random_state=SEED).fit_transform(vectors)
    perplexity = min(15, max(5, (len(vectors) - 1) // 3))
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        metric="cosine",
        max_iter=1500,
        random_state=SEED,
    ).fit_transform(vectors)


def plot_semantic_space(kv, categories, method, out_path, min_words=15):
    words, labels, vectors = _collect_vectors(kv, categories)
    if len(words) < min_words:
        print(f"[skip] 仅覆盖 {len(words)} 个可视化词，跳过 {method.upper()} 图")
        return
    coords = _reduce(vectors, method)
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(12.5, 9.5))
    _scatter(
        coords, words, labels, ax,
        f"腾讯词向量 · {method.upper()} 二维语义空间（{len(words)} 词 / {len(set(labels))} 类）",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out_path}")


def plot_topk_bars(kv, out_path, topn=8):
    plt = setup_matplotlib()
    queries = [q for q in QUERY_WORDS if q in kv.key_to_index]
    if not queries:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()
    for ax in axes[len(queries):]:
        ax.axis("off")
    for ax, query in zip(axes, queries):
        pairs = kv.most_similar(query, topn=topn)
        labels = [w for w, _ in pairs][::-1]
        scores = [s for _, s in pairs][::-1]
        ax.barh(range(len(scores)), scores, color="#4C78A8")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlim(max(0, min(scores) - 0.1), 1.0)
        ax.set_title(f"“{query}” Top-{topn} 近义词")
        ax.set_xlabel("余弦相似度")
        for i, score in enumerate(scores):
            ax.text(score + 0.005, i, f"{score:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out_path}")


def plot_evaluation_overview(retrieval_df, relation_df, cluster_df, out_path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    cats = retrieval_df["category"].tolist()
    y = np.arange(len(cats))
    h = 0.38
    axes[0].barh(y - h / 2, retrieval_df["hit_at_k"], h, label="Hit@5", color="#4C78A8")
    axes[0].barh(y + h / 2, retrieval_df["recall_at_k"], h, label="Recall@5", color="#F58518")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cats)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.0)
    axes[0].set_title("各类别 Top-5 检索指标")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="x", alpha=0.3)

    relations = relation_df["relation"].tolist()
    x = np.arange(len(relations))
    axes[1].bar(x - h / 2, relation_df["hit@1"], h, label="Analogy@1", color="#54A24B")
    axes[1].bar(x + h / 2, relation_df["hit@3"], h, label="Analogy@3", color="#E45756")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(relations)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("各类关系的语义类比准确率")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    sorted_df = cluster_df.sort_values("mean_pairwise_cosine")
    axes[2].barh(sorted_df["category"], sorted_df["mean_pairwise_cosine"], color="#72B7B2")
    for i, value in enumerate(sorted_df["mean_pairwise_cosine"]):
        axes[2].text(value + 0.005, i, f"{value:.3f}", va="center", fontsize=8)
    axes[2].set_xlim(0, 1.0)
    axes[2].set_title("类内词对平均余弦相似度")
    axes[2].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out_path}")


# ----------------------------- 主流程 -----------------------------
def main():
    parser = argparse.ArgumentParser(description="实验一：预训练词向量评估与可视化")
    parser.add_argument("--smoke", action="store_true", help="微型冒烟测试")
    parser.add_argument("--k", type=int, default=5, help="检索 Top-K")
    args = parser.parse_args()

    ensure_dirs()
    seed_everything(SEED)
    suffix = "_smoke" if args.smoke else ""
    kv = load_tencent()
    file_mb = round(TENCENT_PATH.stat().st_size / 1e6, 1)
    print(f"[model] 腾讯词向量 vocab={len(kv)} dim={kv.vector_size} file={file_mb}MB")

    categories = CATEGORIES
    n_query = 5
    if args.smoke:
        categories = dict(list(CATEGORIES.items())[:3])
        n_query = 2

    ret_sum, ret_df = retrieval_metrics(kv, categories, k=args.k, n_query=n_query)
    ana_sum, ana_df, rel_df = analogy_metrics(kv)
    clu_sum, clu_df = cluster_similarity(kv, categories)
    sim_df = similarity_examples(kv)

    summary = {
        "model": "tencent_light",
        "vocab_size": len(kv),
        "dim": kv.vector_size,
        "file_mb": file_mb,
        **ret_sum,
        **ana_sum,
        **clu_sum,
    }
    summary_df = pd.DataFrame([summary])
    print("\n===== 汇总指标 =====")
    print(summary_df.to_string(index=False))

    outputs = {
        "metrics_summary": summary_df,
        "retrieval_by_category": ret_df,
        "analogy_results": ana_df,
        "analogy_by_relation": rel_df,
        "cluster_similarity": clu_df,
        "similarity_examples": sim_df,
    }
    for name, df in outputs.items():
        path = LOG_DIR / f"{name}{suffix}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"[log] {path}")

    save_json(
        {
            "env": env_info(),
            "model": {
                "name": "Tencent AI Lab Chinese Embedding (light)",
                "path": str(TENCENT_PATH),
                "vocab_size": len(kv),
                "dim": kv.vector_size,
                "file_mb": file_mb,
            },
            "eval": {"k": args.k, "smoke": args.smoke, "summary": summary},
        },
        LOG_DIR / f"run_config{suffix}.json",
    )

    plot_semantic_space(kv, categories, "pca", FIG_DIR / f"semantic_space_pca{suffix}.png")
    plot_semantic_space(kv, categories, "tsne", FIG_DIR / f"semantic_space_tsne{suffix}.png")
    plot_topk_bars(kv, FIG_DIR / f"topk_similarity_bars{suffix}.png")
    plot_evaluation_overview(
        ret_df, rel_df, clu_df, FIG_DIR / f"evaluation_overview{suffix}.png"
    )


if __name__ == "__main__":
    main()
