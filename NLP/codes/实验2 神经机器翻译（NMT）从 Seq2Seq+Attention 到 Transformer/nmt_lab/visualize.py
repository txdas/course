"""注意力热图（notebook 第 6 个单元）。"""

from __future__ import annotations

import matplotlib
from matplotlib import font_manager

from .text import EOS, SPECIAL_TOKENS


def _pick_cjk_font() -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("PingFang SC", "Arial Unicode MS", "Heiti TC", "SimHei",
                 "Noto Sans CJK SC", "Source Han Sans SC"):
        if name in available:
            return name
    return None


def plot_attention(
    src_tokens: list[str],
    out_tokens: list[str],
    attention,
    out_path: str | None = None,
):
    """attention: [1, T_out, m] 的张量；返回 matplotlib figure。"""
    if out_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    font = _pick_cjk_font()
    if font:
        plt.rcParams["font.sans-serif"] = [font]
    plt.rcParams["axes.unicode_minus"] = False

    attn = attention[0].detach().cpu().numpy()
    x_labels = src_tokens + [SPECIAL_TOKENS[EOS]]  # 末尾补一列 <eos>
    y_labels = out_tokens or ["<empty>"]

    fig, ax = plt.subplots(figsize=(max(4, len(x_labels) * 0.7), max(3, len(y_labels) * 0.6)))
    cax = ax.matshow(attn[: len(y_labels), : len(x_labels)], cmap="bone")
    fig.colorbar(cax)

    ax.set_xticks(range(len(x_labels)))
    ax.set_yticks(range(len(y_labels)))
    ax.set_xticklabels(x_labels, rotation=90)
    ax.set_yticklabels(y_labels)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.set_xlabel("source")
    ax.set_ylabel("generated")

    if out_path:
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"注意力热图已保存: {out_path}")
    else:
        plt.show()
    return fig
