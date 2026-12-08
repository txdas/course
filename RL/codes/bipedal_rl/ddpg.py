"""
ddpg.py —— Deep Deterministic Policy Gradient

  critic:  最小化 (Q(s,a) - [r + γ(1-d)·Q'(s', μ'(s'))])²
  actor:   最大化 Q(s, μ(s))（确定性策略梯度）
  目标网络做 Polyak 软更新；探索靠在动作上加高斯噪声

已知弱点：单 Q 网络容易过估计、策略对 Q 的误差很敏感 —— 这正是 TD3 要修的问题。
"""
import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from off_policy import (OffPolicyConfig, OffPolicyAgent, QNetwork, DeterministicActor,
                        soft_update, train_off_policy, build_off_policy_act_fn)

ALGO = "ddpg"


@dataclass
class Config(OffPolicyConfig):
    hidden: tuple = (400, 300)
    lr: float = 1e-3
    expl_noise: float = 0.1       # 探索噪声的标准差（动作范围 [-1,1]）


class DDPGAgent(OffPolicyAgent):
    def __init__(self, obs_dim, act_dim, cfg, device):
        super().__init__(device)
        self.cfg = cfg
        self.actor = DeterministicActor(obs_dim, act_dim, cfg.hidden).to(device)
        self.critic = QNetwork(obs_dim, act_dim, cfg.hidden).to(device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.nets = dict(actor=self.actor, critic=self.critic,
                         actor_target=self.actor_target, critic_target=self.critic_target)
        self.optimizers = dict(actor=self.actor_opt, critic=self.critic_opt)

    @torch.no_grad()
    def select_action(self, obs, deterministic=False):
        a = self.actor(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if not deterministic:
            a = a + self.cfg.expl_noise * torch.randn_like(a)
        return a.clamp(-1.0, 1.0).cpu().numpy()

    def update(self, b):
        cfg = self.cfg
        # ---- critic ----
        with torch.no_grad():
            next_a = self.actor_target(b["next_obs"])
            target_q = b["rewards"] + cfg.gamma * (1.0 - b["terminated"]) * \
                self.critic_target(b["next_obs"], next_a)
        critic_loss = F.mse_loss(self.critic(b["obs"], b["actions"]), target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- actor ----
        actor_loss = -self.critic(b["obs"], self.actor(b["obs"])).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        soft_update(self.critic_target, self.critic, cfg.tau)
        soft_update(self.actor_target, self.actor, cfg.tau)
        return dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach())


def make_agent(obs_dim, act_dim, cfg, device):
    return DDPGAgent(obs_dim, act_dim, cfg, device)


build_act_fn = build_off_policy_act_fn(make_agent)


def train(cfg=None, continue_training=False):
    train_off_policy(ALGO, cfg or Config(), make_agent, continue_training)
