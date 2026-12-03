from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_rewards(
    df: pd.DataFrame,
    env_name: str,
    algo_name: str,
    save_path: str,
    window: int = 100,
    reference: float | None = None,
) -> None:
    """绘制每回合原始奖励与滑动平均奖励曲线。"""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        df["episode"],
        df["reward"],
        color="tab:blue",
        alpha=0.06,
        linewidth=0.4,
        label="Episode reward",
    )
    ax.plot(
        df["episode"],
        df["moving_avg_reward"],
        color="tab:orange",
        linewidth=2.0,
        label=f"Moving average ({window} episodes)",
    )

    if reference is not None:
        ax.axhline(
            reference,
            color="tab:red",
            linestyle="--",
            linewidth=1.2,
            label=f"Reference ({reference:g})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(f"{algo_name} on {env_name}")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Plot] 奖励曲线已保存: {path}")


def plot_frames(
    frames: list,
    title: str,
    save_path: str,
) -> None:
    """将若干环境画面按顺序拼接为一张图片，供无头环境留存演示。"""
    if not frames:
        print("[Plot] 无可用画面，跳过保存")
        return

    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]
    for ax, frame in zip(axes, frames):
        ax.imshow(frame)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Plot] 关键帧拼图已保存: {path}")


def plot_comparison(
    curves: list[tuple[str, pd.DataFrame]],
    env_name: str,
    save_path: str,
    window: int = 50,
) -> None:
    """在同一画布对比多个算法的原始奖励与滑动平均奖励。"""
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (label, df) in enumerate(curves):
        color = colors[i % len(colors)]
        ax.plot(
            df["episode"],
            df["reward"],
            color=color,
            alpha=0.06,
            linewidth=0.4,
            label=f"{label} raw",
        )
        ax.plot(
            df["episode"],
            df["moving_avg_reward"],
            color=color,
            linewidth=2.0,
            label=f"{label} moving average ({window})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(f"Algorithm comparison on {env_name}")
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[Plot] 对比曲线已保存: {path}")
