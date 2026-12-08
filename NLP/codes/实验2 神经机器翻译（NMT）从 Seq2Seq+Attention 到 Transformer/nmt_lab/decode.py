"""统一的解码接口（贪心），以及单句翻译。

两个模型都满足 ``forward(src, tgt_in, capture_attention=False) -> (logits, attn)``，
所以解码逻辑可以共用：每生成一个 token，就把「<sos> + 已生成序列」整体再喂一次模型，
取最后一个位置的 logits。本实验句长上限只有十几步，这种写法实现的简洁性远大于算力开销。

``capture_attention=True`` 时才会收集注意力权重（Transformer 版会因此打开
``need_weights=True``，训练/算 BLEU 时无需付这份开销）。
"""

from __future__ import annotations

import torch

from .config import Config
from .text import EOS, SOS, Vocab, tokenize_en


@torch.no_grad()
def greedy_decode(
    model: torch.nn.Module,
    src: torch.Tensor,
    max_steps: int,
    capture_attention: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, list[int]]:
    """返回 (逐位置 logits [1, T, V], 注意力 [1, T, m] 或 None, 生成的 id 列表)。"""
    model.eval()
    device = src.device
    tgt_ids = torch.tensor([[SOS]], dtype=torch.long, device=device)

    step_logits: list[torch.Tensor] = []
    step_attn: list[torch.Tensor] = []
    generated: list[int] = []

    for _ in range(max_steps):
        logits, attn = model(src, tgt_ids, capture_attention=capture_attention)
        last_logits = logits[:, -1]
        step_logits.append(last_logits)
        if capture_attention and attn is not None:
            step_attn.append(attn[:, -1:])

        next_id = int(last_logits.argmax(dim=-1).item())
        if next_id == EOS:
            break
        generated.append(next_id)
        tgt_ids = torch.cat(
            [tgt_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
        )

    attn_out = torch.cat(step_attn, dim=1) if step_attn else None
    return torch.stack(step_logits, dim=1), attn_out, generated


@torch.no_grad()
def translate(
    model: torch.nn.Module,
    text: str,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    cfg: Config,
    device: torch.device,
    capture_attention: bool = True,
) -> tuple[list[str], list[str], torch.Tensor | None]:
    """翻译一句英文，返回 (输入 token, 输出 token, 注意力)。"""
    src_tokens = tokenize_en(text)
    src_ids = src_vocab.encode(src_tokens, add_eos=True)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    _, attn, generated = greedy_decode(
        model, src, cfg.max_steps, capture_attention=capture_attention
    )
    return src_tokens, tgt_vocab.decode(generated), attn
