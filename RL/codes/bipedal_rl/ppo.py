"""
ppo.py —— PPO-Clip：同一批 rollout 数据做多个 epoch 的 minibatch 更新

核心：ratio = π_new(a|s) / π_old(a|s)，用 clip 限制单次更新幅度，避免策略跑偏。
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from on_policy import OnPolicyConfig, train_on_policy, build_on_policy_act_fn

ALGO = "ppo"
build_act_fn = build_on_policy_act_fn


@dataclass
class Config(OnPolicyConfig):
    num_envs: int = 4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    clip_range: float = 0.2


def make_optimizer(params, cfg):
    return torch.optim.Adam(params, lr=cfg.lr, eps=1e-5)


def update(ac, optimizer, data, cfg, device):
    B = data["obs"].shape[0]
    for _ in range(cfg.n_epochs):
        perm = torch.randperm(B, device=device)
        for s in range(0, B, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            new_logp, entropy, value = ac.evaluate_actions(data["obs"][idx], data["actions"][idx])

            adv = data["adv"][idx]
            if len(idx) > 1:                                   # minibatch 级优势标准化
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            log_ratio = new_logp - data["logp"][idx]
            ratio = log_ratio.exp()
            pg_loss = -torch.min(ratio * adv,
                                 torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range) * adv).mean()
            v_loss = F.mse_loss(value, data["returns"][idx])
            loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
            optimizer.step()

    with torch.no_grad():  # 只记录最后一个 minibatch 的诊断量
        approx_kl = ((ratio - 1) - log_ratio).mean().item()
        clip_frac = ((ratio - 1).abs() > cfg.clip_range).float().mean().item()
    return dict(policy_loss=pg_loss.item(), value_loss=v_loss.item(), entropy=entropy.mean().item(),
                approx_kl=approx_kl, clip_frac=clip_frac, std=ac.log_std.exp().mean().item())


def train(cfg=None, continue_training=False):
    train_on_policy(ALGO, cfg or Config(), make_optimizer, update, continue_training)
