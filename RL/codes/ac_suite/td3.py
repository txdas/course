"""TD3 (Twin Delayed DDPG)：在 DDPG 上加三个技巧
  1) Clipped Double-Q：目标值取两个目标 Q 的较小者，缓解过估计；
  2) Target Policy Smoothing：目标动作加截断高斯噪声，让 Q 对动作更平滑；
  3) Delayed Policy Update：critic 每更新 policy_delay 次才更新一次 actor 和所有目标网络。
策略是确定性的，探索靠在动作上加高斯噪声。图像输入时沿用 SAC 的做法：
编码器只由 critic 更新，actor 使用 detach 的特征，并做随机平移增强。"""
import copy

import torch
import torch.nn.functional as F

from networks import DeterministicActor, SACCritic
from offpolicy import OffPolicyAgent
from utils import to_tensor


class TD3(OffPolicyAgent):
    def __init__(self, obs_space, act_space, cfg, device):
        super().__init__(obs_space, act_space, cfg, device)
        self.critic = SACCritic(obs_space, self.act_dim, cfg.hidden, cfg.feat_dim).to(device)
        self.actor = DeterministicActor(self.critic.feat_dim, self.act_dim, cfg.hidden).to(device)
        self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_targ = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.n_updates = 0
        self._actor_loss = 0.0

    @torch.no_grad()
    def _sample(self, obs, deterministic=False):
        a = self.actor(self.critic.encoder(to_tensor(obs, self.device)))
        if not deterministic:  # 探索噪声（在 [-1, 1] 的归一化动作空间里加）
            a = (a + self.cfg.expl_noise * torch.randn_like(a)).clamp(-1.0, 1.0)
        return a.cpu().numpy()

    def state(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])

    @torch.no_grad()
    def _soft_update(self, net, targ):
        for p, tp in zip(net.parameters(), targ.parameters()):
            tp.mul_(1.0 - self.cfg.tau).add_(p, alpha=self.cfg.tau)

    def update(self):
        c = self.cfg
        self.n_updates += 1
        obs, act, rew, nobs, done = self.rb.sample(c.batch_size)
        obs, nobs = self._augment(obs, nobs)

        # 1) Critic: y = r + γ(1-d) min_i Q'_i(s', clip(μ'(s') + ε))，ε ~ clip(N(0, σ²), -c, c)
        with torch.no_grad():
            noise = (torch.randn_like(act) * c.policy_noise).clamp(-c.noise_clip, c.noise_clip)
            na = (self.actor_targ(self.critic_targ.encoder(nobs)) + noise).clamp(-1.0, 1.0)
            tq1, tq2 = self.critic_targ(nobs, na)
            target = rew + c.gamma * (1.0 - done) * torch.min(tq1, tq2)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # 2) 延迟更新 actor 与目标网络: max E[Q1(s, μ(s))]
        if self.n_updates % c.policy_delay == 0:
            feat = self.critic.encoder(obs).detach()
            actor_loss = -self.critic.q.q1_only(feat, self.actor(feat)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._actor_loss = actor_loss.item()
            self._soft_update(self.critic, self.critic_targ)
            self._soft_update(self.actor, self.actor_targ)
        return {"critic_loss": critic_loss.item(), "actor_loss": self._actor_loss, "q_mean": q1.mean().item()}
