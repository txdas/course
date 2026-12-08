"""全局配置与设备/随机种子工具。

notebook 里所有超参散落在各个 cell 中（MAX_LENGTH、max_len=20、range(10)……），
这里收敛成一个 dataclass：训练、评估、推理共用同一份配置，避免"改了一处忘了另一处"。
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch


@dataclass
class Config:
    # ---------- 数据 ----------
    data: str = "~/data/datasets/cmn-eng/cmn.txt"
    limit: int = 0                 # >0 时只读取前 N 行，调试用
    max_len: int = 10              # 单侧最大 token 数（不含 <sos>/<eos>）
    src_vocab_size: int = 7000
    tgt_vocab_size: int = 14000
    batch_size: int = 64
    val_ratio: float = 0.1         # 从数据里切出的验证集比例
    num_workers: int = 0

    # ---------- 训练 ----------
    model: str = "transformer"     # transformer | seq2seq
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05     # 前 5% 的 step 线性 warmup
    min_lr_ratio: float = 0.05     # cosine 衰减的下限（相对 lr）
    seed: int = 42
    device: str = "auto"

    # ---------- 模型 ----------
    hidden_size: int = 128         # GRU 版
    d_model: int = 128             # Transformer 版
    nhead: int = 8                 # 必须整除 d_model
    enc_layers: int = 2
    dec_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1

    # ---------- 评估与保存 ----------
    eval_subset: int = 200         # 计算验证 BLEU 的句数，0 表示跳过
    ckpt_dir: str = "checkpoints"

    @property
    def max_steps(self) -> int:
        """贪心解码最多生成多少步（含 <eos>）。"""
        return self.max_len + 1

    @property
    def pos_max_len(self) -> int:
        """位置编码 / 因果掩码需要覆盖的最大长度。"""
        return self.max_len + 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Config":
        """只接收当前版本认识的字段，兼容旧 checkpoint。"""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
