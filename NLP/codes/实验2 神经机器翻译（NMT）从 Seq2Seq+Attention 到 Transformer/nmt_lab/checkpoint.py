"""checkpoint 读写：权重、词表、配置放在一起，保证可复现。"""

from __future__ import annotations

import os

import torch

from .config import Config, resolve_device
from .models import Seq2SeqRNN, TransformerNMT
from .text import Vocab


def build_model(cfg: Config, src_size: int, tgt_size: int) -> torch.nn.Module:
    if cfg.model == "seq2seq":
        return Seq2SeqRNN(
            src_size, tgt_size,
            hidden_size=cfg.hidden_size,
            dropout=cfg.dropout,
            max_len=cfg.pos_max_len,
        )
    if cfg.model == "transformer":
        return TransformerNMT(
            src_size, tgt_size,
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            enc_layers=cfg.enc_layers,
            dec_layers=cfg.dec_layers,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            max_len=cfg.max_len,
        )
    raise ValueError(f"未知模型类型: {cfg.model}（可选 seq2seq / transformer）")


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    cfg: Config,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    extra: dict | None = None,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model": cfg.model,
        "model_state": model.state_dict(),
        "cfg": cfg.to_dict(),
        "src_itos": src_vocab.itos,
        "tgt_itos": tgt_vocab.itos,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def _normalize_payload(ckpt: dict) -> dict:
    """兼容旧版单文件实现的 checkpoint（config/src_vocab/state_dict 命名）。"""
    if "cfg" in ckpt and "model_state" in ckpt:
        return ckpt
    if "config" not in ckpt or "state_dict" not in ckpt:
        raise ValueError("无法识别的 checkpoint 格式，请用本版 run_nmt.py train 重新训练")

    def itos(vocab: dict[str, int]) -> list[str]:
        return [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]

    return {
        "model": ckpt.get("model"),
        "model_state": ckpt["state_dict"],
        "cfg": ckpt["config"],
        "src_itos": itos(ckpt["src_vocab"]),
        "tgt_itos": itos(ckpt["tgt_vocab"]),
    }


def load_checkpoint(
    path: str, device: str | None = None
) -> tuple[torch.nn.Module, Config, Vocab, Vocab, torch.device]:
    ckpt = _normalize_payload(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    cfg = Config.from_dict(ckpt["cfg"])
    if ckpt.get("model"):
        cfg.model = ckpt["model"]

    src_vocab = Vocab(ckpt["src_itos"])
    tgt_vocab = Vocab(ckpt["tgt_itos"])
    model = build_model(cfg, len(src_vocab), len(tgt_vocab))
    model.load_state_dict(ckpt["model_state"])

    dev = resolve_device(device or cfg.device)
    model.to(dev).eval()
    return model, cfg, src_vocab, tgt_vocab, dev
