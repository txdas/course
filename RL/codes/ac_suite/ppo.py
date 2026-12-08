"""PPO-Clip: 同一批数据做多个 epoch 的 minibatch 更新，用 clip 限制策略变化幅度。"""
import numpy as np
import torch
import torch.nn as nn

from onpolicy import OnPolicyAgent


class PPO(OnPolicyAgent):
    def make_optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, eps=1e-5)

    def update(self, d):
        c = self.cfg
        B = d["obs"].shape[0]
        mb_size = min(c.minibatch_size, B)
        pgs, vls, ents, kls, cfs = [], [], [], [], []
        for _ in range(c.epochs):
            perm = torch.randperm(B, device=self.device)
            for s in range(0, B, mb_size):
                mb = perm[s:s + mb_size]
                logp, ent, val = self.model.evaluate_actions(d["obs"][mb], d["act"][mb])
                log_ratio = logp - d["logp"][mb]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clipfrac = ((ratio - 1).abs() > c.clip).float().mean()
                adv = d["adv"][mb]
                if c.norm_adv:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                # clip 目标: max(-A·r, -A·clip(r)) 等价于 -min(A·r, A·clip(r))
                pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - c.clip, 1 + c.clip)).mean()
                v_loss = 0.5 * (val - d["ret"][mb]).pow(2).mean()
                ent_mean = ent.mean()
                loss = pg_loss + c.vf_coef * v_loss - c.ent_coef * ent_mean
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.optimizer.step()
                pgs.append(pg_loss.item()); vls.append(v_loss.item()); ents.append(ent_mean.item())
                kls.append(approx_kl.item()); cfs.append(clipfrac.item())
            if c.target_kl and np.mean(kls[-(B // mb_size + 1):]) > c.target_kl:
                break  # 策略变化已过大，提前结束本轮更新
        return {"pg_loss": np.mean(pgs), "v_loss": np.mean(vls), "entropy": np.mean(ents),
                "approx_kl": np.mean(kls), "clip_frac": np.mean(cfs)}
