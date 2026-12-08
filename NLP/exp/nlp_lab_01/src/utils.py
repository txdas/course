"""公共工具：随机种子、目录、中文字体、环境信息。"""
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

TENCENT_PATH = Path(
    os.path.expanduser("~/data/models/word2vec/light_Tencent_AILab_ChineseEmbedding.bin")
)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    for d in (LOG_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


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


def env_info() -> dict:
    """运行环境与设备信息（用于环境日志）。"""
    try:
        import torch

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        torch_version = torch.__version__
    except ImportError:
        device, torch_version = "cpu", "not-installed"

    ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    import gensim
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": device,
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "torch": torch_version,
        "gensim": gensim.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
