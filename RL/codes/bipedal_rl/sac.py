"""
sac.py —— Soft Actor-Critic（最大熵 RL，自动调节温度 α）

  目标：J = E[ Σ r_t + α·H(π(·|s_t)) ]
  actor:   tanh 压缩的高斯策略，用重参数化采样；损失 E[α·logπ(a|s) - min(Q1,Q2)(s,a)]
  critic:  双 Q；目标值 r + γ(1-d)·( min(Q1',Q2')(s',a') - α·logπ(a'|s') )，a' ~ π(·|s')
  α:       最小化 -α·(logπ + H_target)，使策略熵逼近 H_target = -act_dim
"""
import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rl_common import mlp
from off_policy import (OffPolicyConfig, OffPolicyAgent, TwinQNetwork,
                        soft_update, train_off_policy, build_off_policy_act_fn)

ALGO = "sac"


@dataclass
class Config(OffPolicyConfig):
    auto_alpha: bool = True
    init_alpha: float = 1.0
    target_entropy: float = None   # None 表示 -act_dim


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden, nn.ReLU)

    def forward(self, obs, deterministic=False):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(-20.0, 2.0)
        dist = Normal(mu, log_std.exp())
        u = mu if deterministic else dist.rsample()          # 重参数化：梯度可传回 actor
        a = torch.tanh(u)
        # tanh 变量替换的修正项：log(1 - tanh(u)^2) = 2(log2 - u - softplus(-2u))，数值更稳定
        logp = dist.log_prob(u).sum(-1) - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class LogAlpha(nn.Module):
    def __init__(self, init_alpha):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(math.log(init_alpha), dtype=torch.float32))


class SACAgent(OffPolicyAgent):
    def __init__(self, obs_dim, act_dim, cfg, device):
        super().__init__(device)
        self.cfg = cfg
        self.target_entropy = -float(act_dim) if cfg.target_entropy is None else cfg.target_entropy
        self.actor = SquashedGaussianActor(obs_dim, act_dim, cfg.hidden).to(device)
        self.critic = TwinQNetwork(obs_dim, act_dim, cfg.hidden).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = LogAlpha(cfg.init_alpha).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.nets = dict(actor=self.actor, critic=self.critic,
                         critic_target=self.critic_target, log_alpha=self.log_alpha)
        self.optimizers = dict(actor=self.actor_opt, critic=self.critic_opt)
        if cfg.auto_alpha:
            self.alpha_opt = torch.optim.Adam(self.log_alpha.parameters(), lr=cfg.lr)
            self.optimizers["alpha"] = self.alpha_opt

    @torch.no_grad()
    def select_action(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a, _ = self.actor(o, deterministic=deterministic)
        return a.cpu().numpy()

    def update(self, b):
        cfg = self.cfg
        alpha = self.log_alpha.value.exp().detach()

        # ---- critic：软 Bellman 目标 ----
        with torch.no_grad():
            next_a, next_logp = self.actor(b["next_obs"])
            tq1, tq2 = self.critic_target(b["next_obs"], next_a)
            target_q = b["rewards"] + cfg.gamma * (1.0 - b["terminated"]) * \
                (torch.min(tq1, tq2) - alpha * next_logp)
        q1, q2 = self.critic(b["obs"], b["actions"])
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- actor ----
        new_a, logp = self.actor(b["obs"])
        q_pi = torch.min(*self.critic(b["obs"], new_a))
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ---- 温度 α ----
        metrics = dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach(),
                       alpha=alpha, entropy=-logp.mean().detach())
        if cfg.auto_alpha:
            alpha_loss = -(self.log_alpha.value * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        soft_update(self.critic_target, self.critic, cfg.tau)
        return metrics


def make_agent(obs_dim, act_dim, cfg, device):
    return SACAgent(obs_dim, act_dim, cfg, device)


build_act_fn = build_off_policy_act_fn(make_agent)


def train(cfg=None, continue_training=False):
    train_off_policy(ALGO, cfg or Config(), make_agent, continue_training)
