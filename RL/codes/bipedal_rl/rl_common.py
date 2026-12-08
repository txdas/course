"""
rl_common.py —— 所有算法共用的基础设施（与具体算法无关）

  BaseConfig        各算法配置的公共字段
  make_env/space_info  环境构造与空间信息
  SubprocVecEnv     多进程向量化环境（done 时子进程内自动 reset，并回传终止观测）
  RunningMeanStd / VecNormalizer   观测归一化 + 奖励缩放（等价于 SB3 的 VecNormalize）
  mlp               可选正交初始化的 MLP 构造器
  Logger / EpisodeTracker / StepTrigger   日志、回合统计、按步数触发
  evaluate_policy / Evaluator   评估与“最佳模型”保存
  save_checkpoint / load_checkpoint / play   检查点与可视化回放
"""
import os
import math
import random
import multiprocessing as mp
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

ENV_ID = "BipedalWalker-v3"
MODEL_DIR = "models"
TB_DIR = "tensorboard_logs"


# =====================================================================
# 配置 / 杂项
# =====================================================================
@dataclass
class BaseConfig:
    env_id: str = ENV_ID
    num_envs: int = 4
    total_timesteps: int = 1_000_000   # 本次运行要训练的环境步数（续训时为“再训练”的步数）
    seed: int = 0
    device: str = "auto"
    eval_freq: int = 10_000            # 每隔多少总环境步评估一次
    n_eval_episodes: int = 5
    log_freq: int = 10_000             # 每隔多少总环境步打印一次


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name="auto"):
    # 小型 MLP 在 CPU 上通常不比 GPU/MPS 慢，这里 auto 只在有 CUDA 时用 GPU
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_env(render_mode=None, env_id=ENV_ID):
    return gym.make(env_id, render_mode=render_mode)


def space_info(env):
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    return obs_dim, act_dim, env.action_space.low, env.action_space.high


def ckpt_paths(algo):
    d = os.path.join(MODEL_DIR, algo)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "last.pt"), os.path.join(d, "best.pt")


# =====================================================================
# 多进程向量化环境
# =====================================================================
def _worker(remote, env_fn):
    env = env_fn()
    ep_ret, ep_len = 0.0, 0
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, r, term, trunc, _ = env.step(data)
                ep_ret += float(r)
                ep_len += 1
                done = bool(term or trunc)
                info = {}
                if done:
                    # 保留“真实”的终止观测：truncation 时用它做 bootstrap，off-policy 时它是 next_obs
                    info = dict(terminal_obs=obs, terminated=bool(term),
                                truncated=bool(trunc and not term),
                                episode_return=ep_ret, episode_length=ep_len)
                    obs, _ = env.reset()
                    ep_ret, ep_len = 0.0, 0
                remote.send((obs, float(r), done, info))
            elif cmd == "reset":
                obs, _ = env.reset(seed=data)
                ep_ret, ep_len = 0.0, 0
                remote.send(obs)
            elif cmd == "close":
                break
    finally:
        env.close()
        remote.close()


class SubprocVecEnv:
    def __init__(self, env_fns):
        ctx = mp.get_context("spawn")  # macOS / Linux 都安全
        self.num_envs = len(env_fns)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in env_fns])
        self.procs = []
        for wr, fn in zip(work_remotes, env_fns):
            p = ctx.Process(target=_worker, args=(wr, fn), daemon=True)
            p.start()
            wr.close()
            self.procs.append(p)

    def reset(self, seed=0):
        for i, r in enumerate(self.remotes):
            r.send(("reset", seed + i))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        obs, rew, done, infos = zip(*[r.recv() for r in self.remotes])
        return (np.stack(obs), np.array(rew, dtype=np.float64),
                np.array(done, dtype=bool), list(infos))

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)


def parse_transition(raw_obs, infos):
    """
    从 step 结果中恢复 off-policy 需要的 (真实 next_obs, terminated)。
    done 的环境里 raw_obs 已经是 reset 后的新观测，真实的下一状态在 info['terminal_obs'] 里；
    terminated 只在真正终止（摔倒/到终点）时为 True，TimeLimit 截断不算（截断仍要 bootstrap）。
    """
    next_obs = raw_obs.copy()
    terminated = np.zeros(len(infos), dtype=np.float32)
    for i, info in enumerate(infos):
        if "terminal_obs" in info:
            next_obs[i] = info["terminal_obs"]
            terminated[i] = float(info["terminated"])
    return next_obs, terminated


# =====================================================================
# 归一化
# =====================================================================
class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64)
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = (self.var * self.count + batch_var * batch_count
              + delta ** 2 * self.count * batch_count / total)
        self.mean, self.var, self.count = new_mean, m2 / total, total

    def state_dict(self):
        return {"mean": torch.as_tensor(self.mean), "var": torch.as_tensor(self.var),
                "count": float(self.count)}

    def load_state_dict(self, d):
        self.mean = np.array(d["mean"], dtype=np.float64)
        self.var = np.array(d["var"], dtype=np.float64)
        self.count = float(d["count"])


class VecNormalizer:
    """观测归一化（滑动均值/方差 + clip）与奖励缩放（按折扣回报的标准差）。
    norm_obs / norm_reward 为 False 时退化为恒等映射，因此 off-policy 算法也可以统一使用。"""

    def __init__(self, obs_dim, num_envs=1, gamma=0.99, norm_obs=True, norm_reward=True,
                 clip_obs=10.0, clip_reward=10.0, eps=1e-8):
        self.obs_rms = RunningMeanStd((obs_dim,))
        self.ret_rms = RunningMeanStd(())
        self.disc_return = np.zeros(num_envs, np.float64)
        self.gamma, self.eps = gamma, eps
        self.norm_obs, self.norm_reward = norm_obs, norm_reward
        self.clip_obs, self.clip_reward = clip_obs, clip_reward

    def normalize_obs(self, obs):
        """只做变换，不更新统计量（评估/回放/终止观测用）"""
        obs = np.asarray(obs)
        if not self.norm_obs:
            return obs.astype(np.float32)
        out = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps)
        return np.clip(out, -self.clip_obs, self.clip_obs).astype(np.float32)

    def update_obs(self, raw_obs):
        """先更新统计量，再返回归一化后的观测（训练采样用）"""
        if self.norm_obs:
            self.obs_rms.update(raw_obs)
        return self.normalize_obs(raw_obs)

    def normalize_reward(self, raw_rew, done):
        if not self.norm_reward:
            return np.array(raw_rew, dtype=np.float64)
        self.disc_return = self.disc_return * self.gamma + raw_rew
        self.ret_rms.update(self.disc_return)
        rew = np.clip(raw_rew / np.sqrt(self.ret_rms.var + self.eps),
                      -self.clip_reward, self.clip_reward)
        self.disc_return[done] = 0.0
        return rew.astype(np.float64)

    def state_dict(self):
        return {"obs_rms": self.obs_rms.state_dict(), "ret_rms": self.ret_rms.state_dict(),
                "norm_obs": self.norm_obs, "norm_reward": self.norm_reward,
                "clip_obs": self.clip_obs, "clip_reward": self.clip_reward}

    def load_state_dict(self, d):
        self.obs_rms.load_state_dict(d["obs_rms"])
        self.ret_rms.load_state_dict(d["ret_rms"])
        self.norm_obs, self.norm_reward = d["norm_obs"], d["norm_reward"]
        self.clip_obs, self.clip_reward = d["clip_obs"], d["clip_reward"]


# =====================================================================
# 网络构造
# =====================================================================
def mlp(in_dim, out_dim, hidden=(64, 64), act=nn.Tanh, ortho=False, last_gain=1.0):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    net = nn.Sequential(*layers)
    if ortho:  # 与 SB3 的 ortho_init 一致：隐藏层 gain=sqrt(2)，输出层用 last_gain
        linears = [m for m in net if isinstance(m, nn.Linear)]
        for m in linears[:-1]:
            nn.init.orthogonal_(m.weight, math.sqrt(2))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(linears[-1].weight, last_gain)
        nn.init.zeros_(linears[-1].bias)
    return net


# =====================================================================
# 日志 / 统计 / 触发器
# =====================================================================
class Logger:
    def __init__(self, log_dir):
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
        except Exception:  # 没装 tensorboard 就只打印
            pass

    def scalars(self, values, step):
        if self.writer is not None:
            for k, v in values.items():
                self.writer.add_scalar(k, v, step)

    def close(self):
        if self.writer is not None:
            self.writer.close()


class EpisodeTracker:
    def __init__(self, maxlen=100):
        self.returns, self.lengths = deque(maxlen=maxlen), deque(maxlen=maxlen)

    def update(self, infos):
        for info in infos:
            if "episode_return" in info:
                self.returns.append(info["episode_return"])
                self.lengths.append(info["episode_length"])

    @property
    def mean_return(self):
        return float(np.mean(self.returns)) if self.returns else float("nan")

    @property
    def mean_length(self):
        return float(np.mean(self.lengths)) if self.lengths else float("nan")


class StepTrigger:
    """总步数每跨过 every 的一个整数倍就触发一次（步数不是整除增长时也适用）"""

    def __init__(self, every, start_step=0):
        self.every, self.bucket = every, start_step // every

    def __call__(self, step):
        b = step // self.every
        if b > self.bucket:
            self.bucket = b
            return True
        return False


# =====================================================================
# 评估 / 最佳模型 / 检查点 / 回放
# =====================================================================
def evaluate_policy(act_fn, env, normalizer, n_episodes, seed=None, render=False):
    """act_fn: 归一化后的单个观测 (obs_dim,) -> 环境动作空间内的动作 (act_dim,)"""
    low, high = env.action_space.low, env.action_space.high
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        done, total = False, 0.0
        while not done:
            action = act_fn(normalizer.normalize_obs(obs))
            obs, r, term, trunc, _ = env.step(np.clip(action, low, high))
            total += float(r)
            done = term or trunc
        returns.append(total)
        if render:
            print(f"第 {ep + 1} 回合结束，本局总得分: {total:.2f}")
    return returns


class Evaluator:
    def __init__(self, eval_env, normalizer, cfg, best_path, logger, start_step=0):
        self.env, self.normalizer = eval_env, normalizer
        self.n_episodes, self.best_path, self.logger = cfg.n_eval_episodes, best_path, logger
        self.trigger = StepTrigger(cfg.eval_freq, start_step)
        self.best = -np.inf

    def maybe_evaluate(self, step, act_fn, save_fn):
        if not self.trigger(step):
            return
        rets = evaluate_policy(act_fn, self.env, self.normalizer, self.n_episodes)
        m = float(np.mean(rets))
        print(f"  Eval @ {step} steps: mean_reward={m:.2f} +/- {np.std(rets):.2f}")
        self.logger.scalars({"eval/mean_reward": m}, step)
        if m > self.best:
            self.best = m
            save_fn(self.best_path)   # 最佳模型连同当时的归一化统计量一起保存
            print("  新的最佳模型！")


def save_checkpoint(path, models, normalizer, global_step, optimizers=None):
    """models / optimizers: {名字: state_dict}"""
    torch.save({"models": models, "optimizers": optimizers or {},
                "normalizer": normalizer.state_dict(), "global_step": global_step}, path)


def load_checkpoint(path):
    # 统一加载到 CPU（numpy 的归一化统计量需要 CPU 张量），再由 load_state_dict 拷贝到目标设备
    return torch.load(path, map_location="cpu", weights_only=True)


def play(algo, build_act_fn, cfg, num_episodes=3, use_best=True):
    """加载检查点并可视化回放。build_act_fn(ckpt, env, cfg, device) -> act_fn"""
    last_path, best_path = ckpt_paths(algo)
    path = best_path if use_best else last_path
    if not os.path.exists(path):
        print(f"错误: 未找到模型文件 {path}，请先运行训练！")
        return
    device = get_device(cfg.device)
    print(f"=== 加载模型 [{algo}/{os.path.basename(path)}] 并启动可视化回放 ===")
    env = make_env("human", cfg.env_id)
    obs_dim = space_info(env)[0]
    ckpt = load_checkpoint(path)
    normalizer = VecNormalizer(obs_dim)
    normalizer.load_state_dict(ckpt["normalizer"])
    act_fn = build_act_fn(ckpt, env, cfg, device)
    evaluate_policy(act_fn, env, normalizer, num_episodes, render=True)
    env.close()
    print("测试回放结束！")
