"""通用工具: 随机种子 / 设备 / 日志 / 评估 / Agent 基类（评估、保存、加载）。"""
import json
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_tensor(x, device):
    """numpy -> tensor。图像保持 uint8，其余转 float32（先在 CPU 转型，避免 MPS 不支持 float64）。"""
    t = torch.as_tensor(np.asarray(x))
    t = t if t.dtype == torch.uint8 else t.float()
    return t.to(device)


class Logger:
    """每行一个 JSON 写入 progress.jsonl；若装了 tensorboard 则同时写 TB。"""

    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.dir = log_dir
        self.f = open(os.path.join(log_dir, "progress.jsonl"), "a")
        self.t0 = time.time()
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(log_dir)
        except Exception:
            pass

    def log(self, step, **kv):
        kv = {k: float(v) for k, v in kv.items()}
        self.f.write(json.dumps({"step": int(step), "time": time.time() - self.t0, **kv}) + "\n")
        self.f.flush()
        if self.tb is not None:
            for k, v in kv.items():
                self.tb.add_scalar(k, v, step)

    def close(self):
        self.f.close()
        if self.tb is not None:
            self.tb.close()


@torch.no_grad()
def evaluate(agent, env, normalize_fn=None, n_episodes=5, seed=10_000):
    """确定性策略评估，返回原始（未归一化）回合回报的均值与标准差。"""
    rets = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            o = obs[None]
            if normalize_fn is not None:
                o = normalize_fn(o)
            a = agent.predict(o, deterministic=True)[0]
            if isinstance(env.action_space, gym.spaces.Box):
                a = np.clip(a, env.action_space.low, env.action_space.high)
            else:
                a = int(a)
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rets.append(total)
    return float(np.mean(rets)), float(np.std(rets))


class BaseAgent:
    """子类需实现: predict(obs_batch, deterministic) / state() / load_state(s) / learn(...)"""

    def _setup_run(self, venv, eval_env, logger):
        self.venv, self.eval_env, self.logger = venv, eval_env, logger
        self.normalizer = venv if getattr(venv, "obs_rms", None) is not None else None
        self.normalize_fn = self.normalizer.normalize_obs if self.normalizer else None
        self.next_eval, self.best_eval = self.cfg.eval_freq, -np.inf
        self.recent_returns = []

    # ---- 保存 / 加载 -------------------------------------------------------
    def save(self, path, meta=None):
        ck = {"agent": self.state(), "meta": meta or getattr(self, "meta", {})}
        rms = getattr(getattr(self, "normalizer", None), "obs_rms", None)
        if rms is not None:
            ck["obs_rms"] = {"mean": rms.mean, "var": rms.var}
        torch.save(ck, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state(ck["agent"])
        return ck

    # ---- 周期评估 ------------------------------------------------------------
    def maybe_eval(self, step, force=False):
        if self.eval_env is None or not (force or step >= self.next_eval):
            return
        mean, std = evaluate(self, self.eval_env, self.normalize_fn, self.cfg.eval_episodes)
        self.logger.log(step, eval_return=mean, eval_std=std)
        print(f"[eval] step={step:>9,d}  return={mean:8.1f} ± {std:.1f}")
        if mean > self.best_eval:
            self.best_eval = mean
            self.save(os.path.join(self.logger.dir, "best.pt"))
        while self.next_eval <= step:
            self.next_eval += self.cfg.eval_freq

    def record_episodes(self, infos, step):
        for ret, length in infos:
            self.recent_returns.append(ret)
            self.logger.log(step, train_return=ret, train_len=length)
        self.recent_returns = self.recent_returns[-20:]

    def mean_recent(self):
        return float(np.mean(self.recent_returns)) if self.recent_returns else float("nan")
