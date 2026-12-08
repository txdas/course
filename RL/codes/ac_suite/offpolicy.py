"""SAC 与 TD3 共用的 off-policy 骨架：动作缩放、环境交互、回放缓冲区、训练循环。
子类只需实现: _sample / update / state / load_state。"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from buffers import ReplayBuffer
from utils import BaseAgent


def random_shift(x, pad=4):
    """x: float (B, C, H, W)。边缘复制填充后随机裁回原尺寸 (DrQ 风格增强)。"""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad,) * 4, mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (n,)).tolist()
    oy = torch.randint(0, 2 * pad + 1, (n,)).tolist()
    return torch.stack([xp[i, :, oy[i]:oy[i] + h, ox[i]:ox[i] + w] for i in range(n)])


class OffPolicyAgent(BaseAgent):
    def __init__(self, obs_space, act_space, cfg, device):
        self.cfg, self.device = cfg, device
        self.obs_space, self.act_space = obs_space, act_space
        self.image = len(obs_space.shape) == 3
        self.act_dim = int(np.prod(act_space.shape))
        self.low, self.high = act_space.low.astype(np.float32), act_space.high.astype(np.float32)

    # -- 网络输出 [-1, 1] <-> 环境动作区间 ------------------------------------------
    def to_env(self, a):
        return self.low + (a + 1.0) * 0.5 * (self.high - self.low)

    def _sample(self, obs, deterministic=False):
        raise NotImplementedError

    def update(self):
        raise NotImplementedError

    def predict(self, obs, deterministic=True):
        return self.to_env(self._sample(obs, deterministic))

    def _augment(self, obs, nobs):
        if self.image:
            return random_shift(obs.float()), random_shift(nobs.float())
        return obs, nobs

    # -- 训练循环 ------------------------------------------------------------------
    def learn(self, venv, eval_env, logger, total_steps):
        c = self.cfg
        self._setup_run(venv, eval_env, logger)
        N = venv.n
        self.rb = ReplayBuffer(c.buffer_size, self.obs_space.shape, venv.obs_dtype, self.act_dim, self.device)
        obs = venv.reset()
        step, t0, stats, next_log = 0, time.time(), {}, 0
        while step < total_steps:
            if step < c.learning_starts:
                a = np.random.uniform(-1, 1, (N, self.act_dim)).astype(np.float32)
            else:
                a = self._sample(obs)
            next_obs, rew, term, trunc, final, infos = venv.step(self.to_env(a))
            real_next = next_obs.copy()
            for i, o in final.items():          # 回合结束时 next_obs 要用真实的最后观测
                real_next[i] = o
            # done 只取 terminated：时间截断时仍然 bootstrap
            self.rb.add(obs, a, rew, real_next, term.astype(np.float32))
            obs = next_obs
            step += N
            self.record_episodes(infos, step)

            if step >= c.learning_starts and self.rb.size >= c.batch_size:
                for _ in range(c.utd * N):
                    stats = self.update()
                if step >= next_log:
                    logger.log(step, **stats)
                    sps = step / (time.time() - t0)
                    kv = "  ".join(f"{k}={v:.3f}" for k, v in stats.items())
                    print(f"step={step:>9,d}  SPS={sps:6.0f}  train_return(20)={self.mean_recent():8.1f}  {kv}")
                    next_log = step + c.log_interval
            self.maybe_eval(step)
        self.maybe_eval(step, force=True)
        return self
