"""画学习曲线。用法: python plot.py runs/hopper_ppo_s0 runs/hopper_ppo_s1 [--key eval_return] [--out curve.png]
多个 run（不同种子）会被插值到同一横轴，画出均值 ± 标准差。"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run, key):
    xs, ys = [], []
    with open(os.path.join(run, "progress.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if key in d:
                xs.append(d["step"]); ys.append(d[key])
    return np.array(xs), np.array(ys)


def smooth(y, k):
    if k <= 1 or len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--key", default="eval_return", help="eval_return 或 train_return")
    p.add_argument("--smooth", type=int, default=1, help="滑动平均窗口（train_return 建议 20+）")
    p.add_argument("--out", default="curve.png")
    a = p.parse_args()
    data = [load(r, a.key) for r in a.runs]
    data = [(x[len(x) - len(smooth(y, a.smooth)):], smooth(y, a.smooth)) for x, y in data if len(x)]
    grid = np.linspace(max(d[0][0] for d in data), min(d[0][-1] for d in data), 200)
    Y = np.stack([np.interp(grid, x, y) for x, y in data])
    plt.figure(figsize=(6, 4))
    plt.plot(grid, Y.mean(0), label=f"mean of {len(Y)} run(s)")
    plt.fill_between(grid, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), alpha=0.25)
    plt.xlabel("environment steps"); plt.ylabel(a.key); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(a.out, dpi=150)
    print("saved", a.out)
