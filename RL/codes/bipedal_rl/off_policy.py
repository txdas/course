"""
off_policy.py —— Off-policy 算法（DDPG / TD3 / SAC）共用部分

  OffPolicyConfig        公共超参
  ReplayBuffer           环形经验回放（支持多环境批量写入；只存 terminated，截断不当作终止）
  QNetwork / TwinQNetwork / DeterministicActor   公用网络
  OffPolicyAgent         算法基类：select_action / update / 状态存取
  soft_update            Polyak 平均
  train_off_policy       通用训练循环：算法只需提供 make_agent

约定：agent 内部的动作统一在 [-1, 1]，训练循环负责映射到环境真实的动作范围。
"""
import os
import math
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
import torch.nn as nn

from rl_common import (BaseConfig, SubprocVecEnv, VecNormalizer, EpisodeTracker, StepTrigger,
                       Logger, Evaluator, mlp, make_env, space_info, get_device, seed_everything,
                       ckpt_paths, save_checkpoint, load_checkpoint, parse_transition, TB_DIR)


@dataclass
class OffPolicyConfig(BaseConfig):
    num_envs: int = 1
    total_timesteps: int = 500_000
    buffer_size: int = 300_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005               # 目标网络软更新系数
    lr: float = 3e-4
    hidden: tuple = (256, 256)
    learning_starts: int = 10_000    # 回放池攒够这么多样本后才开始更新
    gradient_steps: int = 1          # 每个向量化环境步做多少次梯度更新（num_envs>1 时可设为 num_envs 保持 UTD=1）


# ---------------------------------------------------------------------
# 经验回放
# ---------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity):
        self.capacity, self.ptr, self.size = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros((capacity, act_dim), np.float32)
        self.rewards = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)

    def add(self, obs, actions, rewards, next_obs, terminated):
        n = len(obs)
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.obs[idx], self.actions[idx], self.rewards[idx] = obs, actions, rewards
        self.next_obs[idx], self.terminated[idx] = next_obs, terminated
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.size, batch_size)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return dict(obs=t(self.obs), actions=t(self.actions), rewards=t(self.rewards),
                    next_obs=t(self.next_obs), terminated=t(self.terminated))


# ---------------------------------------------------------------------
# 公用网络
# ---------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim + act_dim, 1, hidden, nn.ReLU)

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


class TwinQNetwork(nn.Module):
    """两个独立的 Q 网络（TD3 / SAC 的 clipped double-Q）"""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q1, self.q2 = QNetwork(obs_dim, act_dim, hidden), QNetwork(obs_dim, act_dim, hidden)

    def forward(self, obs, act):
        return self.q1(obs, act), self.q2(obs, act)


class DeterministicActor(nn.Module):
    """DDPG / TD3 的确定性策略：mu(s) = tanh(MLP(s))"""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden, nn.ReLU)

    def forward(self, obs):
        return torch.tanh(self.net(obs))


@torch.no_grad()
def soft_update(target, source, tau):
    for tp, p in zip(target.parameters(), source.parameters()):
        tp.mul_(1.0 - tau).add_(p, alpha=tau)


# ---------------------------------------------------------------------
# Agent 基类
# ---------------------------------------------------------------------
class OffPolicyAgent:
    def __init__(self, device):
        self.device = device
        self.nets = {}        # 名字 -> nn.Module（含目标网络），用于存取检查点
        self.optimizers = {}  # 名字 -> optimizer

    def select_action(self, obs, deterministic=False):
        """obs: (N, obs_dim) numpy -> (N, act_dim) numpy，范围 [-1, 1]"""
        raise NotImplementedError

    def update(self, batch):
        """一次梯度更新，返回 dict[str, 0-dim tensor]（仅日志用）"""
        raise NotImplementedError

    def model_state(self):
        return {k: m.state_dict() for k, m in self.nets.items()}

    def optim_state(self):
        return {k: o.state_dict() for k, o in self.optimizers.items()}

    def load_state(self, ckpt):
        for k, m in self.nets.items():
            m.load_state_dict(ckpt["models"][k])
        for k, o in self.optimizers.items():
            if k in ckpt.get("optimizers", {}):
                o.load_state_dict(ckpt["optimizers"][k])


def make_act_fn(agent, low, high):
    """把 agent 的确定性动作 [-1,1] 映射为环境动作，供评估/回放使用"""
    def act_fn(obs):
        a = agent.select_action(obs[None], deterministic=True)[0]
        return low + (a + 1.0) * 0.5 * (high - low)
    return act_fn


def build_off_policy_act_fn(make_agent):
    def build(ckpt, env, cfg, device):
        obs_dim, act_dim, low, high = space_info(env)
        agent = make_agent(obs_dim, act_dim, cfg, device)
        agent.load_state(ckpt)
        return make_act_fn(agent, low, high)
    return build


# ---------------------------------------------------------------------
# 通用训练循环
# ---------------------------------------------------------------------
def train_off_policy(algo, cfg, make_agent, continue_training=False):
    """make_agent: (obs_dim, act_dim, cfg, device) -> OffPolicyAgent"""
    device = get_device(cfg.device)
    seed_everything(cfg.seed)
    last_path, best_path = ckpt_paths(algo)
    logger = Logger(os.path.join(TB_DIR, algo))
    N = cfg.num_envs

    print(f"=== [{algo}] 创建 {N} 个并行训练环境 ===")
    env = SubprocVecEnv([partial(make_env, None, cfg.env_id) for _ in range(N)])
    eval_env = make_env(None, cfg.env_id)
    obs_dim, act_dim, low, high = space_info(eval_env)

    agent = make_agent(obs_dim, act_dim, cfg, device)
    # off-policy 默认不做观测/奖励归一化（回放池里的旧样本与最新统计量不一致），这里用恒等映射保持接口统一
    normalizer = VecNormalizer(obs_dim, N, cfg.gamma, norm_obs=False, norm_reward=False)
    buffer = ReplayBuffer(obs_dim, act_dim, cfg.buffer_size)
    global_step, resumed = 0, False

    if continue_training and os.path.exists(last_path):
        print(f"=== 从已有模型继续训练: {last_path}（回放池不保存，将重新填充）===")
        ckpt = load_checkpoint(last_path)
        agent.load_state(ckpt)
        global_step, resumed = ckpt["global_step"], True
    else:
        print(f"=== 初始化并开始全新训练 [{algo}] ===")

    save_fn = lambda path: save_checkpoint(path, agent.model_state(), normalizer,
                                           global_step, agent.optim_state())
    scale = lambda a: low + (a + 1.0) * 0.5 * (high - low)
    act_fn = make_act_fn(agent, low, high)
    tracker = EpisodeTracker()
    evaluator = Evaluator(eval_env, normalizer, cfg, best_path, logger, global_step)
    log_trigger = StepTrigger(cfg.log_freq, global_step)

    obs = env.reset(seed=cfg.seed + global_step).astype(np.float32)
    start_step, t0, metrics = global_step, time.time(), {}
    try:
        for _ in range(math.ceil(cfg.total_timesteps / N)):
            # 预热阶段（仅全新训练）用均匀随机动作探索；续训则直接用当前策略
            if not resumed and global_step < cfg.learning_starts:
                action = np.random.uniform(-1.0, 1.0, (N, act_dim)).astype(np.float32)
            else:
                action = agent.select_action(obs)

            raw_next, rew, done, infos = env.step(scale(action))
            global_step += N
            next_obs, terminated = parse_transition(raw_next, infos)
            buffer.add(obs, action, rew, next_obs, terminated)
            tracker.update(infos)
            obs = raw_next.astype(np.float32)

            if buffer.size >= max(cfg.learning_starts, cfg.batch_size):
                for _ in range(cfg.gradient_steps):
                    metrics = agent.update(buffer.sample(cfg.batch_size, device))

            if log_trigger(global_step):
                m = {k: float(v) for k, v in metrics.items()}
                fps = int((global_step - start_step) / (time.time() - t0))
                print(f"[{algo}] steps={global_step} fps={fps} ep_rew={tracker.mean_return:.1f} "
                      f"ep_len={tracker.mean_length:.0f} "
                      + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
                log = {f"train/{k}": v for k, v in m.items()}
                if tracker.returns:
                    log["rollout/ep_rew_mean"] = tracker.mean_return
                logger.scalars(log, global_step)

            evaluator.maybe_evaluate(global_step, act_fn, save_fn)

        save_fn(last_path)
        print(f"模型已成功保存至: {os.path.dirname(last_path)}")
    finally:
        env.close()
        eval_env.close()
        logger.close()
