"""公共工具：随机种子、目录、中文字体、设备与环境日志。"""
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

DATA_DIR = Path(os.path.expanduser("~/data/datasets/msra"))
MODEL_NAME = "bert-base-chinese"


def seed_everything(seed: int = SEED) -> None:
    """固定 python / numpy / torch / CUDA / MPS 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def ensure_dirs() -> None:
    for d in (LOG_DIR, FIG_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_device(prefer: str = "auto") -> "object":
    """自动检测 cuda / mps / cpu，可通过 prefer 强制指定。"""
    import torch

    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_matplotlib():
    """返回使用无界面后端且支持中文的 pyplot。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Hiragino Sans GB",
        "Arial Unicode MS",
        "Heiti TC",
        "Songti SC",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def env_info(device) -> dict:
    """运行环境与设备信息（用于环境日志）。"""
    import sklearn
    import torch
    import transformers

    ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": str(device),
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
