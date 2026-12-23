from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _configure_fonts() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "PingFang SC",
                "Hiragino Sans GB",
                "Noto Sans CJK SC",
                "WenQuanYi Micro Hei",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_figure(fig: plt.Figure, out_base: Path, formats: list[str]) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_base.with_suffix(f".{fmt.lstrip('.')}"))
    plt.close(fig)


def _select_token_axis(rows: list[dict[str, Any]]) -> tuple[str, str]:
    if any(float(r.get("avg_retrieved_tokens", 0.0)) > 0 for r in rows):
        return "avg_retrieved_tokens", "平均检索 Token (Avg Ret Tok)"
    return "avg_prompt_tokens", "平均 Prompt Token (Avg Prompt Tok)"


def _select_score_axis(rows: list[dict[str, Any]]) -> tuple[str, str]:
    if any(r.get("avg_judge") is not None for r in rows):
        return "avg_judge", "平均 Judge 准确率"
    return "avg_f1", "平均 Token-F1"


def plot_pareto_by_category(
    pareto_path: Path,
    out_base: Path,
    formats: list[str],
) -> None:
    rows: list[dict[str, Any]] = json.loads(pareto_path.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"{pareto_path} 为空，无法绘制帕累托散点图")

    token_key, token_label = _select_token_axis(rows)
    score_key, score_label = _select_score_axis(rows)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    methods: list[str] = []
    for r in rows:
        cat = str(r.get("category", "unknown"))
        method = str(r.get("method", "unknown"))
        by_cat[cat].append(r)
        if method not in methods:
            methods.append(method)

    categories = sorted(by_cat.keys())
    n_cats = len(categories)
    ncols = min(3, max(1, n_cats))
    nrows = (n_cats + ncols - 1) // ncols

    cmap = plt.get_cmap("tab10")
    method_colors = {m: cmap(i % 10) for i, m in enumerate(methods)}
    markers = ["o", "s", "^", "D", "P", "X", "v"]
    method_markers = {m: markers[i % len(markers)] for i, m in enumerate(methods)}

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(5.2 * ncols, 4.0 * nrows),
        squeeze=False,
    )

    for idx, cat in enumerate(categories):
        ax = axes[idx // ncols][idx % ncols]
        cat_rows = by_cat[cat]

        # 计算并绘制帕累托前沿折线
        pts = []
        for r in cat_rows:
            x = float(r.get(token_key, 0.0))
            y_raw = r.get(score_key)
            y = float(r.get("avg_f1", 0.0)) if y_raw is None else float(y_raw)
            pts.append((x, y, r))

        pts_sorted = sorted(pts, key=lambda t: (t[0], -t[1]))
        frontier: list[tuple[float, float]] = []
        best_y = -1.0
        for x, y, _ in pts_sorted:
            if y > best_y + 1e-9:
                frontier.append((x, y))
                best_y = y

        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax.plot(
                fx,
                fy,
                linestyle="--",
                linewidth=1.4,
                color="#444444",
                alpha=0.75,
                label="Pareto Frontier" if idx == 0 else "_nolegend_",
                zorder=2,
            )

        for x, y, r in pts:
            method = str(r.get("method", "unknown"))
            is_pareto = bool(r.get("pareto_optimal", False))
            ax.scatter(
                [x],
                [y],
                s=115 if is_pareto else 75,
                color=method_colors[method],
                marker=method_markers[method],
                edgecolors="#111111" if is_pareto else "none",
                linewidths=1.6 if is_pareto else 0.0,
                label=method if idx == 0 else "_nolegend_",
                zorder=4 if is_pareto else 3,
            )
            ax.annotate(
                method,
                (x, y),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                color="#222222",
            )

        ax.set_title(f"{cat} (n={sum(int(r.get('n', 0)) for r in cat_rows)})", fontsize=10, fontweight="bold")
        ax.set_xlabel(token_label, fontsize=9)
        ax.set_ylabel(score_label, fontsize=9)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, linestyle=":", alpha=0.45)

    for idx in range(n_cats, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(len(labels), 5),
            frameon=False,
            bbox_to_anchor=(0.5, 1.03),
            fontsize=9,
        )

    fig.suptitle("分题型准确率 - Token 帕累托散点图", fontsize=13, fontweight="bold", y=1.08)
    fig.tight_layout()
    _save_figure(fig, out_base, formats)


def _load_noise_rows(noise_path: Path | None, demo: bool) -> tuple[list[dict[str, Any]], bool]:
    if noise_path is not None and noise_path.exists():
        text = noise_path.read_text(encoding="utf-8").strip()
        if noise_path.suffix == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            rows = data if isinstance(data, list) else data.get("rows", [])
        return rows, False

    if not demo:
        return [], False

    # 仅在显式开启 --demo-noise 时生成占位数据，便于联调排版
    rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    curves = {
        "naive_rag": [0.72, 0.65, 0.56, 0.44, 0.35],
        "rolling_summary": [0.68, 0.63, 0.57, 0.49, 0.41],
        "structured_mem": [0.76, 0.74, 0.71, 0.66, 0.61],
    }
    rows = []
    for method, vals in curves.items():
        for r, y in zip(rates, vals):
            rows.append(
                {
                    "method": method,
                    "noise_rate": r,
                    "score": y,
                    "std": 0.02,
                }
            )
    return rows, True


def plot_noise_decay(
    noise_path: Path | None,
    out_base: Path,
    formats: list[str],
    demo: bool = False,
) -> None:
    rows, is_demo = _load_noise_rows(noise_path, demo=demo)
    if not rows:
        return

    grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for r in rows:
        method = str(r.get("method", "unknown"))
        rate = float(r.get("noise_rate", 0.0))
        val = r.get("score", r.get("avg_judge", r.get("avg_f1", 0.0)))
        std = float(r.get("std", 0.0))
        grouped[method].append((rate, float(val), std))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cmap = plt.get_cmap("tab10")
    markers = ["o", "s", "^", "D", "P", "X"]

    for i, (method, pts) in enumerate(sorted(grouped.items())):
        pts.sort(key=lambda t: t[0])
        xs = np.array([t[0] * 100.0 for t in pts])
        ys = np.array([t[1] for t in pts])
        stds = np.array([t[2] for t in pts])
        color = cmap(i % 10)
        marker = markers[i % len(markers)]

        ax.plot(xs, ys, marker=marker, linewidth=2.0, color=color, label=method)
        if np.any(stds > 0):
            ax.fill_between(xs, np.clip(ys - stds, 0.0, 1.0), np.clip(ys + stds, 0.0, 1.0), color=color, alpha=0.15)

    ax.set_title("记忆噪声注入下的准确率衰减曲线" + ("（示意数据）" if is_demo else ""), fontsize=12, fontweight="bold")
    ax.set_xlabel("注入过期/矛盾记忆比例 (%)", fontsize=10)
    ax.set_ylabel("准确率 (Judge / F1)", fontsize=10)
    ax.set_ylim(-0.03, 1.02)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=9)

    if is_demo:
        ax.text(
            0.99,
            0.03,
            "Demo placeholder only; replace with real noise-sweep logs.",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#666666",
            style="italic",
        )

    fig.tight_layout()
    _save_figure(fig, out_base, formats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pareto", default="outputs/analysis/pareto_by_category.json")
    parser.add_argument("--noise", default="outputs/analysis/noise_sweep.json")
    parser.add_argument("--out-dir", default="outputs/figures")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--demo-noise", action="store_true", help="无真实噪声扫参文件时生成占位曲线")
    args = parser.parse_args()

    _configure_fonts()
    out_dir = Path(args.out_dir)

    plot_pareto_by_category(
        pareto_path=Path(args.pareto),
        out_base=out_dir / "pareto_by_category",
        formats=args.formats,
    )
    plot_noise_decay(
        noise_path=Path(args.noise) if args.noise else None,
        out_base=out_dir / "noise_decay",
        formats=args.formats,
        demo=args.demo_noise,
    )


if __name__ == "__main__":
    main()
