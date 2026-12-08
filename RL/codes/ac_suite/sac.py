"""SAC (连续动作)：tanh 高斯策略 + 双 Q + 目标网络 + 自动温度 α。
图像输入 (CarRacing) 时：CNN 编码器只由 critic 的损失更新，actor 使用 detach 后的特征，
并对图像做随机平移增强 (DrQ 风格)，否则像素版 SAC 很难训起来。"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from networks import SACCritic, SquashedGaussianActor
from offpolicy import OffPolicyAgent
from utils import to_tensor


class SAC(OffPolicyAgent):
    def __init__(self, obs_space, act_space, cfg, device):
        super().__init__(obs_space, act_space, cfg, device)
        self.critic = SACCritic(obs_space, self.act_dim, cfg.hidden, cfg.feat_dim).to(device)
        self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor = SquashedGaussianActor(self.critic.feat_dim, self.act_dim, cfg.hidden).to(device)
        self.log_alpha = torch.tensor(np.log(cfg.init_alpha), dtype=torch.float32, device=device, requires_grad=True)
        self.target_entropy = -float(self.act_dim)

        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    @torch.no_grad()
    def _sample(self, obs, deterministic=False):
        feat = self.critic.encoder(to_tensor(obs, self.device))
        a, _ = self.actor(feat, deterministic, with_logp=False)
        return a.cpu().numpy()

    def state(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])

    def update(self):
        c = self.cfg
        obs, act, rew, nobs, done = self.rb.sample(c.batch_size)
        obs, nobs = self._augment(obs, nobs)
        alpha = self.log_alpha.exp().detach()

        # 1) Critic: y = r + γ(1-d)(min Q'(s',a') - α log π(a'|s'))
        with torch.no_grad():
            na, nlogp = self.actor(self.critic.encoder(nobs))
            tq1, tq2 = self.critic_targ(nobs, na)
            target = rew + c.gamma * (1.0 - done) * (torch.min(tq1, tq2) - alpha * nlogp)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # 2) Actor: min E[α log π - min Q]；特征 detach，编码器只被 critic 更新
        feat = self.critic.encoder(obs).detach()
        a, logp = self.actor(feat)
        q1p, q2p = self.critic.q(feat, a)
        actor_loss = (alpha * logp - torch.min(q1p, q2p)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # 3) 温度 α: 让策略熵逼近 target_entropy = -|A|
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # 4) 目标网络软更新
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_targ.parameters()):
                tp.mul_(1.0 - c.tau).add_(p, alpha=c.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "alpha": self.log_alpha.exp().item(), "q_mean": q1.mean().item()}
