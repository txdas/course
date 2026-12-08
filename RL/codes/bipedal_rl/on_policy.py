"""
on_policy.py —— On-policy 算法（PPO / A2C）共用部分

  OnPolicyConfig      on-policy 公共超参
  ActorCritic         独立 pi/vf 网络 + 状态无关 log_std（等价于 SB3 MlpPolicy）
  RolloutCollector    采样 n_steps × num_envs 条轨迹，处理 TimeLimit bootstrap，并计算 GAE
  train_on_policy     通用训练循环：算法只需提供 optimizer 构造器和 update_fn
"""
import math
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from rl_common import (BaseConfig, SubprocVecEnv, VecNormalizer, EpisodeTracker, StepTrigger,
                       Logger, Evaluator, mlp, make_env, space_info, get_device, seed_everything,
                       ckpt_paths, save_checkpoint, load_checkpoint, TB_DIR)
import os


@dataclass
class OnPolicyConfig(BaseConfig):
    lr: float = 3e-4
    lr_linear: bool = True           # 线性衰减到 0
    n_steps: int = 2048              # 每个环境每轮 rollout 的步数
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple = (64, 64)
    norm_obs: bool = True
    norm_reward: bool = True
    clip_obs: float = 10.0
    clip_reward: float = 10.0


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(64, 64)):
        super().__init__()
        self.pi = mlp(obs_dim, act_dim, hidden, nn.Tanh, ortho=True, last_gain=0.01)
        self.vf = mlp(obs_dim, 1, hidden, nn.Tanh, ortho=True, last_gain=1.0)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs):
        mean = self.pi(obs)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def get_value(self, obs):
        return self.vf(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.get_value(obs)

    def evaluate_actions(self, obs, actions):
        d = self.dist(obs)
        return d.log_prob(actions).sum(-1), d.entropy().sum(-1), self.get_value(obs)

    @torch.no_grad()
    def deterministic_action(self, obs):
        """单个观测 (obs_dim,) -> 高斯均值动作，用于评估/回放"""
        device = next(self.parameters()).device
        o = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return self.pi(o).squeeze(0).cpu().numpy()


class RolloutCollector:
    def __init__(self, env, ac, normalizer, tracker, cfg, device, obs_dim, act_dim, low, high):
        self.env, self.ac, self.normalizer, self.tracker = env, ac, normalizer, tracker
        self.cfg, self.device, self.low, self.high = cfg, device, low, high
        T, N = cfg.n_steps, cfg.num_envs
        z = lambda *s: torch.zeros(s, device=device)
        self.obs_buf, self.act_buf = z(T, N, obs_dim), z(T, N, act_dim)
        self.logp_buf, self.rew_buf = z(T, N), z(T, N)
        self.done_buf, self.val_buf = z(T, N), z(T, N)
        self.adv_buf, self.ret_buf = z(T, N), z(T, N)
        self.obs = None

    def reset(self, seed):
        self.obs = self.normalizer.update_obs(self.env.reset(seed=seed))

    def collect(self):
        cfg, dev = self.cfg, self.device
        for t in range(cfg.n_steps):
            obs_t = torch.as_tensor(self.obs, device=dev)
            action, logp, value = self.ac.act(obs_t)
            self.obs_buf[t], self.act_buf[t] = obs_t, action        # 缓冲区存未裁剪的动作
            self.logp_buf[t], self.val_buf[t] = logp, value

            raw_obs, raw_rew, done, infos = self.env.step(
                np.clip(action.cpu().numpy(), self.low, self.high))
            self.tracker.update(infos)
            rew = self.normalizer.normalize_reward(raw_rew, done)
            self.obs = self.normalizer.update_obs(raw_obs)

            # TimeLimit 截断（非真正终止）：用 V(s_terminal) 做 bootstrap
            for i, info in enumerate(infos):
                if info.get("truncated"):
                    term_obs = self.normalizer.normalize_obs(info["terminal_obs"])
                    with torch.no_grad():
                        v = self.ac.get_value(torch.as_tensor(term_obs, device=dev).unsqueeze(0))
                    rew[i] += cfg.gamma * v.item()

            self.rew_buf[t] = torch.as_tensor(rew, dtype=torch.float32, device=dev)
            self.done_buf[t] = torch.as_tensor(done, dtype=torch.float32, device=dev)

        self._compute_gae()
        return cfg.n_steps * cfg.num_envs

    def _compute_gae(self):
        cfg, T = self.cfg, self.cfg.n_steps
        with torch.no_grad():
            last_value = self.ac.get_value(torch.as_tensor(self.obs, device=self.device))
        last_gae = torch.zeros(cfg.num_envs, device=self.device)
        for t in reversed(range(T)):
            next_value = last_value if t == T - 1 else self.val_buf[t + 1]
            non_terminal = 1.0 - self.done_buf[t]
            delta = self.rew_buf[t] + cfg.gamma * next_value * non_terminal - self.val_buf[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * non_terminal * last_gae
            self.adv_buf[t] = last_gae
        self.ret_buf = self.adv_buf + self.val_buf

    def data(self):
        """展平成 (T*N, ...) 的训练数据"""
        return dict(obs=self.obs_buf.reshape(-1, self.obs_buf.shape[-1]),
                    actions=self.act_buf.reshape(-1, self.act_buf.shape[-1]),
                    logp=self.logp_buf.reshape(-1), adv=self.adv_buf.reshape(-1),
                    returns=self.ret_buf.reshape(-1))


def build_on_policy_act_fn(ckpt, env, cfg, device):
    obs_dim, act_dim, _, _ = space_info(env)
    ac = ActorCritic(obs_dim, act_dim, cfg.hidden).to(device)
    ac.load_state_dict(ckpt["models"]["model"])
    ac.eval()
    return ac.deterministic_action


def train_on_policy(algo, cfg, make_optimizer, update_fn, continue_training=False):
    """
    algo:           名字（决定模型/日志目录）
    make_optimizer: (params, cfg) -> optimizer
    update_fn:      (ac, optimizer, data, cfg, device) -> dict[str, float]，一次 rollout 后的参数更新
    """
    device = get_device(cfg.device)
    seed_everything(cfg.seed)
    last_path, best_path = ckpt_paths(algo)
    logger = Logger(os.path.join(TB_DIR, algo))

    print(f"=== [{algo}] 创建 {cfg.num_envs} 个并行训练环境与预处理流水线 ===")
    env = SubprocVecEnv([partial(make_env, None, cfg.env_id) for _ in range(cfg.num_envs)])
    eval_env = make_env(None, cfg.env_id)
    obs_dim, act_dim, low, high = space_info(eval_env)

    ac = ActorCritic(obs_dim, act_dim, cfg.hidden).to(device)
    optimizer = make_optimizer(ac.parameters(), cfg)
    normalizer = VecNormalizer(obs_dim, cfg.num_envs, cfg.gamma, cfg.norm_obs, cfg.norm_reward,
                               cfg.clip_obs, cfg.clip_reward)
    global_step = 0

    if continue_training and os.path.exists(last_path):
        print(f"=== 从已有模型继续训练: {last_path}（同时恢复归一化统计量）===")
        ckpt = load_checkpoint(last_path)
        ac.load_state_dict(ckpt["models"]["model"])
        optimizer.load_state_dict(ckpt["optimizers"]["optimizer"])
        normalizer.load_state_dict(ckpt["normalizer"])
        global_step = ckpt["global_step"]
    else:
        print(f"=== 初始化并开始全新训练 [{algo}] ===")

    save_fn = lambda path: save_checkpoint(path, {"model": ac.state_dict()}, normalizer,
                                           global_step, {"optimizer": optimizer.state_dict()})
    tracker = EpisodeTracker()
    evaluator = Evaluator(eval_env, normalizer, cfg, best_path, logger, global_step)
    log_trigger = StepTrigger(cfg.log_freq, global_step)
    collector = RolloutCollector(env, ac, normalizer, tracker, cfg, device,
                                 obs_dim, act_dim, low, high)
    collector.reset(cfg.seed + global_step)

    n_updates = math.ceil(cfg.total_timesteps / (cfg.n_steps * cfg.num_envs))
    start_step, t0, metrics = global_step, time.time(), {}
    try:
        for update in range(1, n_updates + 1):
            lr = cfg.lr * (1 - (update - 1) / n_updates) if cfg.lr_linear else cfg.lr
            for g in optimizer.param_groups:
                g["lr"] = lr

            global_step += collector.collect()
            metrics = update_fn(ac, optimizer, collector.data(), cfg, device)

            if log_trigger(global_step):
                fps = int((global_step - start_step) / (time.time() - t0))
                print(f"[{algo}] steps={global_step} fps={fps} ep_rew={tracker.mean_return:.1f} "
                      f"ep_len={tracker.mean_length:.0f} lr={lr:.2e} "
                      + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
                log = {f"train/{k}": v for k, v in metrics.items()}
                log["train/lr"] = lr
                if tracker.returns:
                    log["rollout/ep_rew_mean"] = tracker.mean_return
                logger.scalars(log, global_step)

            evaluator.maybe_evaluate(global_step, ac.deterministic_action, save_fn)

        save_fn(last_path)
        print(f"模型与归一化状态已成功保存至: {os.path.dirname(last_path)}")
    finally:
        env.close()
        eval_env.close()
        logger.close()
