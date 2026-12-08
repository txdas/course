"""Transformer 版 NMT（notebook 第 3 个单元的重写）。

相对 notebook 的稳定化改动（每一条都对应一个"训练不稳/不收敛"的具体原因）：

1. Pre-LN（``norm_first=True``）：LayerNorm 放在子层之前，残差直通，
   小模型 + 小数据下梯度不会在深层被反复缩放，允许更大学习率；
2. ``activation="gelu"``：比 ReLU 更平滑，配合 Pre-LN 是当前默认配置；
3. embedding 乘 ``sqrt(d_model)`` 并用 N(0, 0.02) 初始化：
   notebook 用 PyTorch 默认的 N(0,1) 初始化 embedding，再与 O(1) 的位置编码相加，
   输入方差过大，训练初期 loss 会剧烈震荡；
4. mask 全部用 bool（``True`` = 屏蔽）：去掉 notebook 里 ``.to(torch.float)`` 的
   历史包袱，同时**补上 ``memory_key_padding_mask``**——否则解码器会去注意编码器的
   <pad> 位置，这是最常见的静默错误；
5. 因果掩码作为 buffer 预先算好，前向时切片复用，避免每步新建张量（对 MPS 更友好）；
6. 输出层保持 logits，不做 log_softmax，与 ``CrossEntropyLoss`` 严格配对
   （配合训练脚本里的 label smoothing）。

关于注意力可视化（本节重点）：
``nn.Transformer`` 内部调用 ``F.multi_head_attention_forward(..., need_weights=False)``，
外部拿不到权重。这里改为**继承 ``nn.TransformerEncoderLayer`` / ``TransformerDecoderLayer``
并显式重写 Pre-LN 前向**，因此可以在最后一层解码器的交叉注意力上打开
``need_weights=True``，返回形状 ``[B, T_tgt, T_src]`` 的权重（默认在 head 维求平均）。
子模块命名与 PyTorch 完全一致（``transformer.decoder.layers.*.multihead_attn``），
所以之前训练好的 checkpoint 可以直接加载，无需重新训练。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..text import PAD


class PositionalEncoding(nn.Module):
    """正弦/余弦位置编码，buffer 不参与优化，也不进入 checkpoint。"""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 64):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model 必须为偶数，当前 {d_model}")

        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class _EncoderLayer(nn.TransformerEncoderLayer):
    """与 PyTorch 等价的编码层，但把 Pre-LN 的结构写清楚，便于阅读与教学。"""

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if self.norm_first:
            x = src + self._self_attention(self.norm1(src), src_mask, src_key_padding_mask)
            x = x + self._feed_forward(self.norm2(x))
        else:
            x = self.norm1(src + self._self_attention(src, src_mask, src_key_padding_mask))
            x = self.norm2(x + self._feed_forward(x))
        return x

    def _self_attention(self, x, attn_mask, key_padding_mask):
        attn_out, _ = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.dropout1(attn_out)

    def _feed_forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class _AttentionDecoderLayer(nn.TransformerDecoderLayer):
    """解码层：显式重写前向，并可在交叉注意力上抓取权重。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture_attention = False
        self.last_cross_attention: torch.Tensor | None = None

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        tgt_is_causal=False,
        memory_is_causal=False,
    ):
        if self.norm_first:
            x = tgt + self._self_attention(self.norm1(tgt), tgt_mask, tgt_key_padding_mask)
            x = x + self._cross_attention(
                self.norm2(x), memory, memory_mask, memory_key_padding_mask
            )
            x = x + self._feed_forward(self.norm3(x))
        else:
            x = self.norm1(
                tgt + self._self_attention(tgt, tgt_mask, tgt_key_padding_mask)
            )
            x = self.norm2(
                x + self._cross_attention(x, memory, memory_mask, memory_key_padding_mask)
            )
            x = self.norm3(x + self._feed_forward(x))
        return x

    def _self_attention(self, x, attn_mask, key_padding_mask):
        attn_out, _ = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.dropout1(attn_out)

    def _cross_attention(self, x, memory, attn_mask, key_padding_mask):
        # 关键：只有需要画热图时才打开 need_weights，训练时不付这份额外开销
        if self.capture_attention:
            attn_out, weights = self.multihead_attn(
                x, memory, memory,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=True,   # 对 8 个 head 求平均
            )
            # weights: [B, T_tgt, T_src]，True 的 padding 位置权重为 0
            self.last_cross_attention = weights.detach()
        else:
            attn_out, _ = self.multihead_attn(
                x, memory, memory,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            self.last_cross_attention = None
        return self.dropout2(attn_out)

    def _feed_forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerNMT(nn.Module):
    def __init__(
        self,
        src_size: int,
        tgt_size: int,
        d_model: int = 128,
        nhead: int = 8,
        enc_layers: int = 2,
        dec_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 12,
        pad: int = PAD,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 nhead({nhead}) 整除")

        self.d_model = d_model
        self.pad = pad
        self.embed_scale = math.sqrt(d_model)
        self.max_len = max_len

        self.src_emb = nn.Embedding(src_size, d_model, padding_idx=pad)
        self.tgt_emb = nn.Embedding(tgt_size, d_model, padding_idx=pad)
        self.pos_enc = PositionalEncoding(d_model, dropout, max_len + 2)

        # 用与 nn.Transformer 相同的子模块命名，保证旧 checkpoint 可直接加载
        self.transformer = nn.Module()
        self.transformer.encoder = nn.TransformerEncoder(
            _EncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=enc_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,  # Pre-LN 走不了 fast path，关掉免得报警
        )
        self.transformer.decoder = nn.TransformerDecoder(
            _AttentionDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=dec_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.fc_out = nn.Linear(d_model, tgt_size)

        # 因果掩码：True = 不允许注意（上三角）
        causal = torch.triu(
            torch.ones(max_len + 2, max_len + 2, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", causal, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (self.src_emb, self.tgt_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[self.pad].zero_()
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor | None = None,
        capture_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """返回 (logits [B,n,V], 交叉注意力 [B,n,m] 或 None)。

        注意力取自**最后一层解码器**、对所有 head 求平均；``capture_attention=False``
        时完全走普通（更快的）注意力路径，训练不受影响。
        """
        if tgt_in is None:
            raise ValueError("TransformerNMT.forward 需要 tgt_in，请用 nmt_lab.decode 生成。")

        tgt_len = tgt_in.size(1)
        if tgt_len > self.causal_mask.size(0):
            raise ValueError(
                f"目标序列长度 {tgt_len} 超过位置编码上限 {self.causal_mask.size(0)}，"
                "请增大 Config.max_len 或检查解码步数。"
            )

        src_pad_mask = src.eq(self.pad)          # [B, m] True = 忽略
        tgt_pad_mask = tgt_in.eq(self.pad)       # [B, n] True = 忽略

        src_feat = self.pos_enc(self.src_emb(src) * self.embed_scale)
        tgt_feat = self.pos_enc(self.tgt_emb(tgt_in) * self.embed_scale)

        memory = self.transformer.encoder(
            src_feat, src_key_padding_mask=src_pad_mask
        )
        decoder = self.transformer.decoder
        decoder.layers[-1].capture_attention = capture_attention
        out = decoder(
            tgt_feat,
            memory,
            tgt_mask=self.causal_mask[:tgt_len, :tgt_len],
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,  # notebook 漏掉的 mask
        )
        attn = decoder.layers[-1].last_cross_attention if capture_attention else None
        return self.fc_out(out), attn
