"""网络结构: MLP / Nature-CNN / A2C&PPO 的 ActorCritic / SAC 的 Actor 与双 Q 网络。"""
import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


def layer_init(layer, std=math.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def mlp(sizes, act=nn.ReLU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class NatureCNN(nn.Module):
    """输入 uint8 (B, C, H, W)，内部除以 255。"""

    def __init__(self, in_shape, feat_dim=512):
        super().__init__()
        c, h, w = in_shape
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, 8, 4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, 2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, 1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, c, h, w)).shape[1]
        self.fc = nn.Sequential(layer_init(nn.Linear(n, feat_dim)), nn.ReLU())
        self.out_dim = feat_dim

    def forward(self, x):
        return self.fc(self.conv(x.float() / 255.0))


# --------------------------------------------------------------------------- #
# A2C / PPO
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    """向量观测: Actor / Critic 各用一个 tanh-MLP；图像观测: 共享 CNN 编码器。
    离散动作 -> Categorical；连续动作 -> 对角高斯（状态无关的 log_std）。"""

    def __init__(self, obs_space, act_space, hidden=64, init_log_std=0.0):
        super().__init__()
        self.image = len(obs_space.shape) == 3
        self.discrete = isinstance(act_space, gym.spaces.Discrete)
        if self.image:
            self.encoder = NatureCNN(obs_space.shape, 512)
            feat = 512
            self.actor_body, self.critic_body = nn.Identity(), nn.Identity()
        else:
            d = obs_space.shape[0]
            self.encoder = nn.Identity()
            feat = hidden

            def body():
                return nn.Sequential(
                    layer_init(nn.Linear(d, hidden)), nn.Tanh(),
                    layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
                )
            self.actor_body, self.critic_body = body(), body()
        if self.discrete:
            self.pi = layer_init(nn.Linear(feat, act_space.n), 0.01)
        else:
            adim = int(np.prod(act_space.shape))
            self.pi = layer_init(nn.Linear(feat, adim), 0.01)
            self.log_std = nn.Parameter(torch.full((adim,), float(init_log_std)))
        self.v = layer_init(nn.Linear(feat, 1), 1.0)

    def _dist(self, h):
        if self.discrete:
            return Categorical(logits=self.pi(h))
        mean = self.pi(h)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def forward(self, obs):
        z = self.encoder(obs)
        return self._dist(self.actor_body(z)), self.v(self.critic_body(z)).squeeze(-1)

    def value(self, obs):
        return self.v(self.critic_body(self.encoder(obs))).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        dist, value = self(obs)
        if deterministic:
            action = dist.probs.argmax(-1) if self.discrete else dist.mean
        else:
            action = dist.sample()
        logp = dist.log_prob(action)
        if not self.discrete:
            logp = logp.sum(-1)
        return action, logp, value

    def evaluate_actions(self, obs, action):
        dist, value = self(obs)
        logp, ent = dist.log_prob(action), dist.entropy()
        if not self.discrete:
            logp, ent = logp.sum(-1), ent.sum(-1)
        return logp, ent, value


# --------------------------------------------------------------------------- #
# SAC
# --------------------------------------------------------------------------- #
class SquashedGaussianActor(nn.Module):
    """输入特征 (向量观测本身 或 CNN 特征)，输出 tanh 压缩后落在 [-1, 1] 的动作及其 log 概率。"""

    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

    def __init__(self, feat_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, feat, deterministic=False, with_logp=True):
        h = self.net(feat)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        if not with_logp:
            return a, None
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        # tanh 的变量替换修正项: log(1 - tanh(u)^2) = 2*(log2 - u - softplus(-2u))
        logp = logp - (2 * (math.log(2.0) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class DeterministicActor(nn.Module):
    """TD3 的确定性策略 μ(s)：输出经 tanh 压缩到 [-1, 1]。"""

    def __init__(self, feat_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(),
        )

    def forward(self, feat):
        return self.net(feat)


class TwinQ(nn.Module):
    def __init__(self, feat_dim, act_dim, hidden=256):
        super().__init__()
        self.q1 = mlp([feat_dim + act_dim, hidden, hidden, 1])
        self.q2 = mlp([feat_dim + act_dim, hidden, hidden, 1])

    def forward(self, feat, act):
        x = torch.cat([feat, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_only(self, feat, act):
        """TD3 的 actor 更新只用 Q1。"""
        return self.q1(torch.cat([feat, act], dim=-1)).squeeze(-1)


class SACCritic(nn.Module):
    """编码器 (图像: CNN；向量: Identity) + 双 Q 头。Actor 复用该编码器的特征，但梯度被 detach。"""

    def __init__(self, obs_space, act_dim, hidden=256, feat_dim=256):
        super().__init__()
        if len(obs_space.shape) == 3:
            self.encoder = NatureCNN(obs_space.shape, feat_dim)
            self.feat_dim = feat_dim
        else:
            self.encoder = nn.Identity()
            self.feat_dim = obs_space.shape[0]
        self.q = TwinQ(self.feat_dim, act_dim, hidden)

    def forward(self, obs, act):
        return self.q(self.encoder(obs), act)
