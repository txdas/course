"""GRU + Bahdanau 注意力的 Seq2Seq（notebook 第 2 个单元）。

对外统一接口：``forward(src, tgt_in) -> (logits, attention)``
  * ``src``      [B, m]  源语言 id
  * ``tgt_in``   [B, n]  目标语言 id，**已包含开头的 <sos>**
  * ``logits``   [B, n, V]  未做 softmax，直接配 CrossEntropyLoss
  * ``attention``[B, n, m] 或 None

与 notebook 的两处修正：
  1. teacher forcing 的输入对齐：第 i 步解码后应喂 ``tgt_in[:, i+1]``，
     notebook 写成 ``tgt_in[:, i]``，整体错开一帧，模型几乎学不到东西；
  2. 注意力对 padding 位置做 mask，热图上不会再出现虚假的 <pad> 权重。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..text import PAD, SOS


class EncoderRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size, padding_idx=PAD)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.gru(embedded)
        return outputs, hidden


class BahdanauAttention(nn.Module):
    """加性注意力：e = v^T tanh(W q + U k)，在源句长度维上 softmax。"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.Wa = nn.Linear(hidden_size, hidden_size, bias=False)
        self.Ua = nn.Linear(hidden_size, hidden_size, bias=False)
        self.Va = nn.Linear(hidden_size, 1, bias=False)

    def forward(
        self,
        query: torch.Tensor,       # [B, 1, H]
        keys: torch.Tensor,        # [B, m, H]
        key_mask: torch.Tensor | None = None,  # [B, m], True=有效位置
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.Va(torch.tanh(self.Wa(query) + self.Ua(keys)))  # [B, m, 1]
        scores = scores.transpose(1, 2)                               # [B, 1, m]
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.unsqueeze(1), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)                            # [B, 1, H]
        return context, weights


class AttnDecoderRNN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        output_size: int,
        dropout: float = 0.1,
        max_len: int = 12,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_len = max_len
        self.embedding = nn.Embedding(output_size, hidden_size, padding_idx=PAD)
        self.attention = BahdanauAttention(hidden_size)
        self.gru = nn.GRU(2 * hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        memory: torch.Tensor,              # [B, m, H] 编码器输出
        hidden: torch.Tensor,              # [1, B, H] 编码器末状态
        tgt_in: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        batch_size = memory.size(0)
        device = memory.device
        decoder_input = torch.full(
            (batch_size, 1), SOS, dtype=torch.long, device=device
        )

        step_count = tgt_in.size(1) if tgt_in is not None else self.max_len
        logits_list: list[torch.Tensor] = []
        attn_list: list[torch.Tensor] = []

        for i in range(step_count):
            logits, hidden, attn = self.forward_step(
                decoder_input, hidden, memory, src_mask
            )
            logits_list.append(logits)
            attn_list.append(attn)

            if tgt_in is not None:
                # teacher forcing：第 i 步输出对应 tgt_in[:, i+1]（见文件头说明）
                if i + 1 < step_count:
                    decoder_input = tgt_in[:, i + 1].unsqueeze(1)
            else:
                # 推理：用自己上一步的预测
                decoder_input = logits.argmax(dim=-1, keepdim=True).detach()

        return torch.cat(logits_list, dim=1), torch.cat(attn_list, dim=1), None

    def forward_step(
        self,
        decoder_input: torch.Tensor,   # [B, 1]
        hidden: torch.Tensor,          # [1, B, H]
        memory: torch.Tensor,          # [B, m, H]
        src_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(decoder_input))  # [B, 1, H]
        query = hidden.permute(1, 0, 2)                          # [B, 1, H]
        context, attn = self.attention(query, memory, src_mask)  # [B,1,H], [B,1,m]
        gru_input = torch.cat((embedded, context), dim=-1)       # [B, 1, 2H]
        output, hidden = self.gru(gru_input, hidden)
        logits = self.out(output)                                # [B, 1, V]
        return logits, hidden, attn


class Seq2SeqRNN(nn.Module):
    def __init__(
        self,
        src_size: int,
        tgt_size: int,
        hidden_size: int = 128,
        dropout: float = 0.1,
        max_len: int = 12,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.encoder = EncoderRNN(src_size, hidden_size, dropout)
        self.decoder = AttnDecoderRNN(hidden_size, tgt_size, dropout, max_len)

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor | None = None,
        capture_attention: bool = False,  # GRU 版始终返回注意力，仅为接口统一
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory, hidden = self.encoder(src)
        src_mask = src.ne(PAD)
        # 注意力权重按解码步 concat 成 [B, n, m]
        logits, attn, _ = self.decoder(memory, hidden, tgt_in, src_mask)
        return logits, attn
