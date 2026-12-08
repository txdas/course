"""
td3.py —— Twin Delayed DDPG = DDPG + 三个技巧

  1. Clipped double-Q：两个 critic，目标值取 min(Q1', Q2')，抑制过估计
  2. Delayed policy update：critic 每更新 policy_delay 次，actor 与目标网络才更新一次
  3. Target policy smoothing：目标动作加（截断的）噪声，使 Q 在动作维度上更平滑
"""
import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from off_policy import (OffPolicyConfig, OffPolicyAgent, TwinQNetwork, DeterministicActor,
                        soft_update, train_off_policy, build_off_policy_act_fn)

ALGO = "td3"


@dataclass
class Config(OffPolicyConfig):
    hidden: tuple = (400, 300)
    lr: float = 1e-3
    expl_noise: float = 0.1       # 与环境交互时的探索噪声
    policy_noise: float = 0.2     # 目标策略平滑噪声
    noise_clip: float = 0.5
    policy_delay: int = 2


class TD3Agent(OffPolicyAgent):
    def __init__(self, obs_dim, act_dim, cfg, device):
        super().__init__(device)
        self.cfg, self.updates = cfg, 0
        self.actor = DeterministicActor(obs_dim, act_dim, cfg.hidden).to(device)
        self.critic = TwinQNetwork(obs_dim, act_dim, cfg.hidden).to(device)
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
        self.updates += 1
        # ---- critic：目标动作平滑 + clipped double-Q ----
        with torch.no_grad():
            noise = (torch.randn_like(b["actions"]) * cfg.policy_noise
                     ).clamp(-cfg.noise_clip, cfg.noise_clip)
            next_a = (self.actor_target(b["next_obs"]) + noise).clamp(-1.0, 1.0)
            tq1, tq2 = self.critic_target(b["next_obs"], next_a)
            target_q = b["rewards"] + cfg.gamma * (1.0 - b["terminated"]) * torch.min(tq1, tq2)
        q1, q2 = self.critic(b["obs"], b["actions"])
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        metrics = dict(critic_loss=critic_loss.detach(), q1=q1.mean().detach())

        # ---- 延迟的 actor 与目标网络更新 ----
        if self.updates % cfg.policy_delay == 0:
            actor_loss = -self.critic.q1(b["obs"], self.actor(b["obs"])).mean()  # 只用 Q1
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            soft_update(self.critic_target, self.critic, cfg.tau)
            soft_update(self.actor_target, self.actor, cfg.tau)
            metrics["actor_loss"] = actor_loss.detach()
        return metrics


def make_agent(obs_dim, act_dim, cfg, device):
    return TD3Agent(obs_dim, act_dim, cfg, device)


build_act_fn = build_off_policy_act_fn(make_agent)


def train(cfg=None, continue_training=False):
    train_off_policy(ALGO, cfg or Config(), make_agent, continue_training)
