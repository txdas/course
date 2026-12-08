"""RolloutBuffer (A2C/PPO, 含 GAE) 与 ReplayBuffer (SAC)。"""
import numpy as np
import torch


class RolloutBuffer:
    """存放 (T, N) 形状的 on-policy 数据。

    约定: done[t] = 第 t 步执行后回合是否结束 (terminated 或 truncated)。
    被截断(truncated)的回合，调用方已把 gamma*V(final_obs) 加进了 reward，
    所以这里统一把 done 当作"不再向后 bootstrap"即可。
    """

    def __init__(self, T, N, obs_shape, obs_dtype, act_shape, act_dtype, device, gamma, lam):
        self.T, self.N, self.gamma, self.lam = T, N, gamma, lam
        z = lambda shape, dt: torch.zeros(shape, dtype=dt, device=device)
        self.obs = z((T, N, *obs_shape), obs_dtype)
        self.act = z((T, N, *act_shape), act_dtype)
        self.logp, self.rew, self.done, self.val = (z((T, N), torch.float32) for _ in range(4))
        self.adv = self.ret = None

    def add(self, t, obs, act, logp, rew, done, val):
        self.obs[t], self.act[t], self.logp[t] = obs, act, logp
        self.rew[t], self.done[t], self.val[t] = rew, done, val

    @torch.no_grad()
    def compute_gae(self, last_value):
        adv = torch.zeros_like(self.rew)
        last = torch.zeros(self.N, device=self.rew.device)
        for t in reversed(range(self.T)):
            next_v = last_value if t == self.T - 1 else self.val[t + 1]
            nonterm = 1.0 - self.done[t]
            delta = self.rew[t] + self.gamma * next_v * nonterm - self.val[t]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[t] = last
        self.adv, self.ret = adv, adv + self.val

    def flatten(self):
        f = lambda x: x.reshape(self.T * self.N, *x.shape[2:])
        return {k: f(getattr(self, k)) for k in ("obs", "act", "logp", "val", "adv", "ret")}


class ReplayBuffer:
    """numpy 环形缓冲区。图像以 uint8 存储；np.zeros 是惰性分配，容量大也不会立刻占满内存。"""

    def __init__(self, capacity, obs_shape, obs_dtype, act_dim, device):
        self.cap, self.ptr, self.size, self.device = capacity, 0, 0, device
        self.obs = np.zeros((capacity, *obs_shape), obs_dtype)
        self.next_obs = np.zeros((capacity, *obs_shape), obs_dtype)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)

    def add(self, obs, act, rew, next_obs, done):
        n = len(obs)
        idx = (self.ptr + np.arange(n)) % self.cap
        self.obs[idx], self.next_obs[idx], self.act[idx] = obs, next_obs, act
        self.rew[idx], self.done[idx] = rew, done
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, batch_size)
        t = lambda x: torch.as_tensor(x[idx]).to(self.device)
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.done)
