"""全局路径配置：模型与训练产物的默认保存目录。

默认保存根目录：~/data/models/qwen2.5-0.5b
可通过环境变量 LLM_MODEL_DIR 覆盖。

HuggingFace 下载缓存默认目录：.cache/huggingface（相对仓库目录）
可通过环境变量 HF_HOME 覆盖。

目录结构::

    ~/data/models/qwen2.5-0.5b/
    ├── sft_alpaca_zh_output/         # SFT 训练过程目录（checkpoints）
    ├── sft_final_adapter/            # SFT 最终 LoRA 适配器
    ├── dpo_ultrafeedback_zh_output/  # DPO 训练过程目录（checkpoints）
    └── dpo_final_aligned_model/      # DPO 最终 LoRA 适配器

    .cache/huggingface/               # HuggingFace 下载缓存（基础权重 + 数据集）

注意：本模块必须在 import transformers / datasets 之前导入，
因为它会设置 HF_HOME、HF_ENDPOINT 等环境变量。
"""

from __future__ import annotations

import os
from pathlib import Path

# 必须在导入 transformers 或 datasets 之前设置

# ==========================================
# 模型与数据
# ==========================================
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B")
SFT_DATASET_ID = os.environ.get("SFT_DATASET_ID", "shibing624/alpaca-zh")
DPO_DATASET_ID = os.environ.get("DPO_DATASET_ID", "opencsg/UltraFeedback-chinese")
DPO_DATASET_FILE = "ultrafeedback_zh_binarized_random.parquet"

# ==========================================
# 默认保存目录（核心配置）
# ==========================================
MODEL_ROOT = Path(
    os.environ.get("LLM_MODEL_DIR", "~/data/models/qwen2.5-0.5b")
).expanduser().resolve()

# HuggingFace 缓存目录：基础模型权重、tokenizer、数据集都落在这里
# 默认在仓库根目录下的 .cache/huggingface，可用环境变量 HF_HOME 覆盖
REPO_ROOT = Path(__file__).resolve().parent.parent
HF_HOME = Path(
    os.environ.get("HF_HOME", REPO_ROOT / ".cache" / "huggingface")
).expanduser().resolve()

# 必须在导入 transformers 之前设置，否则不生效
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_HOME / "hub"))

# ==========================================
# 各阶段产物目录
# ==========================================
SFT_OUTPUT_DIR = MODEL_ROOT / "sft_alpaca_zh_output"      # 训练过程 / checkpoints
SFT_ADAPTER_DIR = MODEL_ROOT / "sft_final_adapter"        # SFT 最终 adapter
DPO_OUTPUT_DIR = MODEL_ROOT / "dpo_ultrafeedback_zh_output"
DPO_ADAPTER_DIR = MODEL_ROOT / "dpo_final_aligned_model"  # DPO 最终 adapter

ALL_DIRS = (
    MODEL_ROOT,
    HF_HOME,
    SFT_OUTPUT_DIR,
    SFT_ADAPTER_DIR,
    DPO_OUTPUT_DIR,
    DPO_ADAPTER_DIR,
)


def ensure_dirs() -> Path:
    """创建全部产物目录，返回模型根目录。"""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    return MODEL_ROOT


def show() -> None:
    """打印当前路径配置，便于排查“模型存到哪里了”。"""
    print(f"MODEL_ID        : {MODEL_ID}")
    print(f"MODEL_ROOT      : {MODEL_ROOT}")
    print(f"HF_HOME         : {HF_HOME}")
    print(f"HF_ENDPOINT     : {os.environ.get('HF_ENDPOINT')}")
    print(f"SFT_OUTPUT_DIR  : {SFT_OUTPUT_DIR}")
    print(f"SFT_ADAPTER_DIR : {SFT_ADAPTER_DIR}")
    print(f"DPO_OUTPUT_DIR  : {DPO_OUTPUT_DIR}")
    print(f"DPO_ADAPTER_DIR : {DPO_ADAPTER_DIR}")


if __name__ == "__main__":
    ensure_dirs()
    show()
