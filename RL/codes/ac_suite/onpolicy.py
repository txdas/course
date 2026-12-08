"""A2C 与 PPO 共用的 on-policy 训练骨架：采样 rollout -> GAE -> update()。
两个算法只在 update() 上不同。"""
import math
import time

import gymnasium as gym
import numpy as np
import torch

from buffers import RolloutBuffer
from networks import ActorCritic
from utils import BaseAgent, to_tensor


class OnPolicyAgent(BaseAgent):
    def __init__(self, obs_space, act_space, cfg, device):
        self.cfg, self.device = cfg, device
        self.obs_space, self.act_space = obs_space, act_space
        self.model = ActorCritic(obs_space, act_space, cfg.hidden, getattr(cfg, "init_log_std", 0.0)).to(device)
        self.optimizer = self.make_optimizer()

    # -- 子类实现 ---------------------------------------------------------------
    def make_optimizer(self):
        raise NotImplementedError

    def update(self, data):
        raise NotImplementedError

    # -- 接口 ----------------------------------------------------------------------
    def state(self):
        return {"model": self.model.state_dict()}

    def load_state(self, s):
        self.model.load_state_dict(s["model"])

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        a, _, _ = self.model.act(to_tensor(obs, self.device), deterministic)
        return a.cpu().numpy()

    # -- 训练循环 --------------------------------------------------------------
    def learn(self, venv, eval_env, logger, total_steps):
        c, dev = self.cfg, self.device
        self._setup_run(venv, eval_env, logger)
        T, N = c.n_steps, venv.n
        batch = T * N
        n_iters = max(1, math.ceil(total_steps / batch))
        discrete = isinstance(self.act_space, gym.spaces.Discrete)
        act_shape = () if discrete else self.act_space.shape
        buf = RolloutBuffer(
            T, N, self.obs_space.shape, torch.uint8 if self.model.image else torch.float32,
            act_shape, torch.int64 if discrete else torch.float32, dev, c.gamma, c.gae_lambda,
        )
        obs = venv.reset()
        step, t0 = 0, time.time()
        for it in range(n_iters):
            if c.lr_decay:
                for g in self.optimizer.param_groups:
                    g["lr"] = c.lr * (1.0 - it / n_iters)
            # ------------------ 采样 ------------------
            for t in range(T):
                obs_t = to_tensor(obs, dev)
                act, logp, val = self.model.act(obs_t)
                next_obs, rew, term, trunc, final, infos = venv.step(act.cpu().numpy())
                rew = torch.as_tensor(rew, dtype=torch.float32, device=dev)
                # 时间截断 != 真正终止：用 V(最后观测) 做 bootstrap
                idx = [i for i in final if trunc[i] and not term[i]]
                if idx:
                    fo = to_tensor(np.stack([final[i] for i in idx]), dev)
                    with torch.no_grad():
                        rew[idx] += c.gamma * self.model.value(fo)
                done = torch.as_tensor(term | trunc, dtype=torch.float32, device=dev)
                buf.add(t, obs_t, act, logp, rew, done, val)
                obs = next_obs
                step += N
                self.record_episodes(infos, step)
            with torch.no_grad():
                last_v = self.model.value(to_tensor(obs, dev))
            buf.compute_gae(last_v)
            # ------------------ 更新 ------------------
            stats = self.update(buf.flatten())
            logger.log(step, **stats)
            if (it + 1) % c.log_interval == 0 or it == n_iters - 1:
                sps = step / (time.time() - t0)
                kv = "  ".join(f"{k}={v:.3f}" for k, v in stats.items())
                print(f"step={step:>9,d}  SPS={sps:6.0f}  train_return(20)={self.mean_recent():8.1f}  {kv}")
            self.maybe_eval(step)
        self.maybe_eval(step, force=True)
        return self
