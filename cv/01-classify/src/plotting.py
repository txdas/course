import os
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt


def _draw_stage_markers(
    ax: plt.Axes,
    s1_end_epoch: Optional[int],
    s2_start_epoch: Optional[int],
    y_pos_ratio: float = 0.92,
) -> None:
    if not s1_end_epoch or s1_end_epoch <= 0:
        return

    y_min, y_max = ax.get_ylim()
    label_y = y_min + (y_max - y_min) * y_pos_ratio

    # Stage 1 冻结结束竖线
    ax.axvline(
        x=s1_end_epoch,
        color="#d97706",
        linestyle="--",
        linewidth=1.3,
        alpha=0.9,
        label="Stage 1 Freeze End" if not s2_start_epoch else None,
    )
    ax.text(
        s1_end_epoch - 0.15,
        label_y,
        f"Freeze End (ep {s1_end_epoch})",
        color="#b45309",
        fontsize=8.5,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.85),
    )

    # Stage 2 解冻开始竖线（紧邻 s1_end_epoch 时错开标注高度避免遮挡）
    if s2_start_epoch is not None and s2_start_epoch > 0:
        ax.axvline(
            x=s2_start_epoch,
            color="#2563eb",
            linestyle=":",
            linewidth=1.5,
            alpha=0.95,
        )
        lower_y = y_min + (y_max - y_min) * (y_pos_ratio - 0.14)
        ax.text(
            s2_start_epoch + 0.15,
            lower_y,
            f"Unfreeze Start (ep {s2_start_epoch})",
            color="#1d4ed8",
            fontsize=8.5,
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#eff6ff", edgecolor="#60a5fa", alpha=0.85),
        )


def plot_experiment_curves(results: List[Dict[str, Any]], out_dir: str = "./outputs") -> None:
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False

    n_groups = len(results)
    if n_groups == 0:
        return

    # 1. 每个模型组各自的 Loss 与 Accuracy 变化图
    fig, axes = plt.subplots(n_groups, 2, figsize=(12.5, 4.2 * n_groups), squeeze=False)
    for idx, res in enumerate(results):
        hist = res["history"]
        epochs_x = list(range(1, len(hist["train_loss"]) + 1))
        group_label = str(res["group"])
        boundary = res.get("stage_boundary") or {}
        s1_end = boundary.get("s1_end_epoch")
        s2_start = boundary.get("s2_start_epoch")

        ax_loss = axes[idx][0]
        ax_loss.plot(epochs_x, hist["train_loss"], label="Train Loss")
        ax_loss.plot(epochs_x, hist["val_loss"], label="Val Loss")
        ax_loss.set_title(f"{group_label} - Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("CrossEntropy Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.4)
        ax_loss.legend(loc="upper right")
        if "Group C" in group_label or s1_end:
            _draw_stage_markers(ax_loss, s1_end, s2_start)

        ax_acc = axes[idx][1]
        ax_acc.plot(epochs_x, hist["train_acc"], label="Train Acc (%)")
        ax_acc.plot(epochs_x, hist["val_acc"], label="Val Acc (%)")
        ax_acc.set_title(f"{group_label} - Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Top-1 Accuracy (%)")
        ax_acc.grid(True, linestyle="--", alpha=0.4)
        ax_acc.legend(loc="lower right")
        if "Group C" in group_label or s1_end:
            _draw_stage_markers(ax_acc, s1_end, s2_start, y_pos_ratio=0.55)

    plt.tight_layout()
    curves_path = os.path.join(out_dir, "group_training_curves.png")
    plt.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 2. 各组验证集准确率横向对比曲线
    fig_cmp, ax_cmp = plt.subplots(figsize=(9, 5))
    for res in results:
        val_acc_seq = res["history"]["val_acc"]
        epochs_x = list(range(1, len(val_acc_seq) + 1))
        ax_cmp.plot(epochs_x, val_acc_seq, label=str(res["group"]))

    ax_cmp.set_title("CIFAR-10 Validation Accuracy Comparison")
    ax_cmp.set_xlabel("Epoch")
    ax_cmp.set_ylabel("Validation Accuracy (%)")
    ax_cmp.grid(True, linestyle="--", alpha=0.4)
    ax_cmp.legend()
    plt.tight_layout()

    cmp_path = os.path.join(out_dir, "val_acc_comparison.png")
    plt.savefig(cmp_path, dpi=150)
    plt.close(fig_cmp)

    print(f"训练曲线图已保存至: {curves_path} 与 {cmp_path}")
