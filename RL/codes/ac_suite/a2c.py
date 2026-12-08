"""A2C: 同步优势 Actor-Critic。每个 rollout 只做一次整批梯度更新。"""
import torch
import torch.nn as nn

from onpolicy import OnPolicyAgent


class A2C(OnPolicyAgent):
    def make_optimizer(self):
        # 经典 A2C 使用 RMSprop(alpha=0.99, eps=1e-5)
        return torch.optim.RMSprop(self.model.parameters(), lr=self.cfg.lr, alpha=0.99, eps=1e-5)

    def update(self, d):
        c = self.cfg
        logp, ent, val = self.model.evaluate_actions(d["obs"], d["act"])
        adv = d["adv"]
        if c.norm_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg_loss = -(logp * adv).mean()              # Actor: -log π · A
        v_loss = 0.5 * (val - d["ret"]).pow(2).mean()  # Critic: (V - R)^2
        ent_mean = ent.mean()
        loss = pg_loss + c.vf_coef * v_loss - c.ent_coef * ent_mean
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
        self.optimizer.step()
        return {"pg_loss": pg_loss.item(), "v_loss": v_loss.item(), "entropy": ent_mean.item()}
