"""DQNAgent:封装在线网络 / 目标网络 / 优化器,以及动作选择、一次梯度更新、存取档。"""
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DQNConfig
from .networks import build_q_network


class DQNAgent:
    def __init__(self, cfg: DQNConfig, obs_shape, n_actions: int, device):
        self.cfg, self.obs_shape, self.n_actions, self.device = cfg, tuple(obs_shape), int(n_actions), device
        self.q = build_q_network(self.obs_shape, self.n_actions, cfg).to(device)
        self.q_target = build_q_network(self.obs_shape, self.n_actions, cfg).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.updates = 0

    # ------------------------------------------------------------------ 与环境交互
    @torch.no_grad()
    def act(self, obs, eps: float = 0.0, deterministic: bool = False):
        """obs: (N, *obs_shape) 的 numpy 数组 -> (N,) 动作。

        deterministic=True 时切到 eval 模式(关闭 Noisy 噪声),用于评估。
        """
        was_training = self.q.training
        if deterministic:
            self.q.eval()
        x = torch.as_tensor(obs, device=self.device)
        actions = self.q(x).argmax(dim=1).cpu().numpy()
        if deterministic and was_training:
            self.q.train()
        if eps > 0:
            mask = np.random.rand(len(actions)) < eps
            actions[mask] = np.random.randint(self.n_actions, size=int(mask.sum()))
        return actions

    # ------------------------------------------------------------------ 学习
    def learn(self, batch: dict):
        """一次梯度更新。返回 dict(loss, q_mean, td):td 为逐样本 TD 误差(numpy),供 PER 更新优先级。"""
        cfg, dev = self.cfg, self.device
        S = torch.as_tensor(batch["s"], device=dev)
        S2 = torch.as_tensor(batch["s2"], device=dev)
        A = torch.as_tensor(batch["a"], device=dev)
        R = torch.as_tensor(batch["r"], device=dev)
        D = torch.as_tensor(batch["d"], device=dev)
        W = torch.as_tensor(batch["w"], device=dev)

        if cfg.noisy:                                            # 每次更新前重采样噪声
            self.q.reset_noise()
            self.q_target.reset_noise()

        q_sa = self.q(S).gather(1, A.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if cfg.double:                                       # 在线网络选动作,目标网络评估
                a_star = self.q(S2).argmax(dim=1, keepdim=True)
                q_next = self.q_target(S2).gather(1, a_star).squeeze(1)
            else:
                q_next = self.q_target(S2).max(dim=1)[0]
            y = R + cfg.gamma * (1.0 - D) * q_next               # D 只在"真正终止"时为 1
        td = y - q_sa
        loss = (W * F.smooth_l1_loss(q_sa, y, reduction="none")).mean()   # Huber × IS 权重

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), cfg.grad_clip)
        self.optimizer.step()
        self.updates += 1
        return dict(loss=loss.item(), q_mean=q_sa.mean().item(), td=td.detach().cpu().numpy())

    def sync_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    # ------------------------------------------------------------------ 存取档
    def save(self, path, **meta):
        ckpt = dict(
            model=self.q.state_dict(), target=self.q_target.state_dict(),
            optimizer=self.optimizer.state_dict(), updates=self.updates,
            config=asdict(self.cfg), obs_shape=self.obs_shape, n_actions=self.n_actions,
            meta={k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in meta.items()},
        )
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, path)                                    # 原子替换,避免中断时留下半个文件

    def load_state(self, ckpt: dict, load_optimizer: bool = True):
        self.q.load_state_dict(ckpt["model"])
        self.q_target.load_state_dict(ckpt["target"])
        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.updates = ckpt.get("updates", 0)

    @classmethod
    def from_checkpoint(cls, path, device, load_optimizer: bool = False):
        """只凭 checkpoint 重建智能体(配置、观测形状、动作数都存在文件里),用于评估 / 回放。"""
        ckpt = torch.load(path, map_location=device)
        cfg = DQNConfig(**ckpt["config"])
        agent = cls(cfg, ckpt["obs_shape"], ckpt["n_actions"], device)
        agent.load_state(ckpt, load_optimizer=load_optimizer)
        return agent, ckpt
