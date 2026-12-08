"""
a2c.py —— Advantage Actor-Critic（同步版）

与 PPO 共用采样与 GAE，区别只在更新：
  - 每个 rollout 只做 1 次梯度更新（数据只用一次，所以不需要 ratio/clip）
  - 策略损失就是 -E[logπ(a|s)·A]
  - rollout 很短（n_steps=8）但并行环境多（16 个），默认用 RMSprop
默认超参参考 RL Zoo 的 BipedalWalker 设置（未启用 gSDE），A2C 在此环境上通常需要更多步数。
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from on_policy import OnPolicyConfig, train_on_policy, build_on_policy_act_fn

ALGO = "a2c"
build_act_fn = build_on_policy_act_fn


@dataclass
class Config(OnPolicyConfig):
    num_envs: int = 16
    total_timesteps: int = 2_000_000
    n_steps: int = 8
    lr: float = 9.6e-4
    gae_lambda: float = 0.9
    vf_coef: float = 0.4
    normalize_advantage: bool = True


def make_optimizer(params, cfg):
    return torch.optim.RMSprop(params, lr=cfg.lr, alpha=0.99, eps=1e-5)


def update(ac, optimizer, data, cfg, device):
    logp, entropy, value = ac.evaluate_actions(data["obs"], data["actions"])
    adv = data["adv"]
    if cfg.normalize_advantage and len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    pg_loss = -(adv * logp).mean()
    v_loss = F.mse_loss(value, data["returns"])
    loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
    optimizer.step()
    return dict(policy_loss=pg_loss.item(), value_loss=v_loss.item(), entropy=entropy.mean().item(),
                std=ac.log_std.exp().mean().item())


def train(cfg=None, continue_training=False):
    train_on_policy(ALGO, cfg or Config(), make_optimizer, update, continue_training)
