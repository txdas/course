"""带 Luong（general）注意力的 GRU 编码器-解码器 Seq2Seq 模型。"""
import random

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 256, hid_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hid_dim, batch_first=True)

    def forward(self, src: torch.Tensor, lengths: torch.Tensor):
        emb = self.dropout(self.emb(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden


class LuongAttention(nn.Module):
    """score(h_t, h_s) = h_t^T W h_s，对编码器 padding 位置做 mask。"""

    def __init__(self, hid_dim: int):
        super().__init__()
        self.W = nn.Linear(hid_dim, hid_dim, bias=False)

    def forward(self, hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: torch.Tensor):
        energy = torch.bmm(self.W(encoder_outputs), hidden.unsqueeze(2)).squeeze(2)
        energy = energy.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(energy, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 256, hid_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.attn = LuongAttention(hid_dim)
        self.gru = nn.GRU(emb_dim + hid_dim, hid_dim, batch_first=True)
        self.fc = nn.Linear(hid_dim * 2 + emb_dim, vocab_size)

    def forward(self, input_tokens, hidden, encoder_outputs, mask):
        emb = self.dropout(self.emb(input_tokens))
        context, weights = self.attn(hidden[-1], encoder_outputs, mask)
        rnn_input = torch.cat([emb, context], dim=1).unsqueeze(1)
        output, hidden = self.gru(rnn_input, hidden)
        logits = self.fc(torch.cat([output.squeeze(1), context, emb], dim=1))
        return logits, hidden, weights


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim=256, hid_dim=512, dropout=0.2):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, emb_dim, hid_dim, dropout)
        self.decoder = Decoder(tgt_vocab_size, emb_dim, hid_dim, dropout)
        self.tgt_vocab_size = tgt_vocab_size

    @staticmethod
    def make_mask(src: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        return (positions < lengths.unsqueeze(1)).long()

    def forward(self, src, src_len, tgt, teacher_forcing_ratio: float = 0.5):
        batch_size, tgt_len = tgt.size()
        outputs = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size, device=src.device)
        mask = self.make_mask(src, src_len)
        encoder_outputs, hidden = self.encoder(src, src_len)

        input_tokens = tgt[:, 0]
        for t in range(1, tgt_len):
            logits, hidden, _ = self.decoder(input_tokens, hidden, encoder_outputs, mask)
            outputs[:, t] = logits
            use_gold = random.random() < teacher_forcing_ratio
            input_tokens = tgt[:, t] if use_gold else logits.argmax(dim=1)
        return outputs

    @torch.no_grad()
    def translate(self, src, src_len, max_len: int = 32, bos: int = 1, eos: int = 2):
        """批量贪心解码，返回 token id 列表（不含 <bos>）。"""
        batch_size = src.size(0)
        mask = self.make_mask(src, src_len)
        encoder_outputs, hidden = self.encoder(src, src_len)

        input_tokens = torch.full((batch_size,), bos, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)
        outputs = [[] for _ in range(batch_size)]
        for _ in range(max_len):
            logits, hidden, _ = self.decoder(input_tokens, hidden, encoder_outputs, mask)
            next_tokens = logits.argmax(dim=1)
            for i in range(batch_size):
                if not finished[i]:
                    outputs[i].append(int(next_tokens[i]))
            finished |= next_tokens == eos
            if bool(finished.all()):
                break
            input_tokens = next_tokens
        return outputs
