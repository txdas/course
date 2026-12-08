"""通用工具:设备选择、随机种子、ε 调度、CSV 日志、评估循环。"""
import csv
import os
import random

import numpy as np
import torch


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LinearSchedule:
    """从 start 线性衰减到 end,持续 duration 步,之后保持 end。"""

    def __init__(self, start, end, duration):
        self.start, self.end, self.duration = start, end, max(1, duration)

    def __call__(self, step):
        frac = min(1.0, step / self.duration)
        return self.start + frac * (self.end - self.start)


class CSVLogger:
    """追加写 CSV;文件已存在(续训)时不重复写表头。"""

    def __init__(self, path, header):
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.fp = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.fp)
        if new:
            self.writer.writerow(header)
            self.fp.flush()

    def log(self, *row):
        self.writer.writerow(row)
        self.fp.flush()

    def close(self):
        self.fp.close()


def evaluate(agent, env, episodes: int, eps: float = 0.0, seed=None, max_steps: int = 100_000):
    """在单个(未向量化的)环境上评估;返回 (回报列表, 步数列表)。

    回报是**原始奖励**之和(不做任何训练用的缩放/裁剪)。
    """
    returns, lengths = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        done, total, steps = False, 0.0, 0
        while not done and steps < max_steps:
            action = agent.act(obs[None], eps, deterministic=True)[0]
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total += reward
            steps += 1
            done = terminated or truncated
        returns.append(float(total))
        lengths.append(steps)
    return returns, lengths
