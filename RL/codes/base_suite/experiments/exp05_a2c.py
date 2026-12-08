import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.base_agent import BaseAgent
from core.plotter import plot_frames, plot_rewards
from core.trainer import StepTrainer

BASE_DIR = Path(__file__).resolve().parent.parent


class Actor(nn.Module):
    """状态到连续高斯策略的均值与标准差。"""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(obs)
        mu = torch.tanh(self.mu_head(features))
        # 限制 σ ∈ [0.22, 1.65]：避免策略塌缩到边界导致 log_prob 数值爆炸
        std = self.log_std.clamp(-1.5, 0.5).exp().expand_as(mu)
        return mu, std


class Critic(nn.Module):
    """状态价值网络 V(s)。"""

    def __init__(self, obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class A2CAgent(BaseAgent):
    """A2C：n-step 优势估计 + 连续高斯策略 + 熵正则。"""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        lr: float = 7e-4,
        gamma: float = 0.99,
        n_step: int = 32,
        entropy_coef: float = 0.01,
        critic_coef: float = 0.5,
        reward_scale: float = 0.01,
        max_grad_norm: float = 0.5,
        seed: int = 0,
        device: Optional[str] = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.n_step = n_step
        self.entropy_coef = entropy_coef
        self.critic_coef = critic_coef
        self.reward_scale = reward_scale
        self.max_grad_norm = max_grad_norm

        torch.manual_seed(seed)
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.actor = Actor(obs_dim, action_dim, hidden_dim).to(self.device)
        self.critic = Critic(obs_dim, hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr
        )
        self.buffer: List[Dict[str, Any]] = []

    def select_action(self, obs: Any, training: bool = True) -> np.ndarray:
        state = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            mu, std = self.actor(state.unsqueeze(0))
            if training:
                action = Normal(mu, std).sample()
            else:
                action = mu
        return action.squeeze(0).clamp(-1.0, 1.0).cpu().numpy()

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self.buffer.append(
            {
                "obs": np.asarray(batch["obs"], dtype=np.float32),
                "action": np.asarray(batch["action"], dtype=np.float32),
                "reward": float(batch["reward"]) * self.reward_scale,
            }
        )
        # 攒满 n 步或回合结束才做一次更新
        if len(self.buffer) < self.n_step and not batch["done"]:
            return {}
        return self._flush(batch["next_obs"], bool(batch["done"]))

    def _flush(self, next_obs: Any, done: bool) -> Dict[str, float]:
        obs = torch.as_tensor(
            np.stack([t["obs"] for t in self.buffer]), device=self.device
        )
        actions = torch.as_tensor(
            np.stack([t["action"] for t in self.buffer]), device=self.device
        )
        rewards = [t["reward"] for t in self.buffer]

        values = self.critic(obs)
        with torch.no_grad():
            if done:
                bootstrap = 0.0
            else:
                nxt = torch.as_tensor(
                    np.asarray(next_obs, dtype=np.float32), device=self.device
                )
                bootstrap = float(self.critic(nxt.unsqueeze(0)).item())

        # n-step 折扣回报 G_t = Σ γ^k r_{t+k} + γ^n V(s_{t+n})
        returns = np.zeros(len(rewards), dtype=np.float32)
        running = bootstrap
        for i in reversed(range(len(rewards))):
            running = rewards[i] + self.gamma * running
            returns[i] = running
        return_tensor = torch.as_tensor(returns, device=self.device)
        advantages = return_tensor - values.detach()
        # 优势标准化：进一步降低策略梯度方差
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        mu, std = self.actor(obs)
        dist = Normal(mu, std)
        log_probs = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)

        actor_loss = -(log_probs * advantages).mean()
        critic_loss = F.mse_loss(values, return_tensor)
        loss = (
            actor_loss
            + self.critic_coef * critic_loss
            - self.entropy_coef * entropy.mean()
        )

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            self.max_grad_norm,
        )
        self.optimizer.step()

        stats = {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy.mean().item()),
        }
        self.buffer.clear()
        return stats

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )
        print(f"[Save] 模型权重已保存: {path}")

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"[Load] 模型权重已加载: {path}")


def run_rgb_demo(
    agent: A2CAgent, seed: int = 3_000_000, max_steps: int = 1000
) -> None:
    """无头环境下采集关键帧并保存为拼图。"""
    env = gym.make("LunarLander-v3", continuous=True, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    total_reward = 0.0
    steps = 0
    for _ in range(max_steps):
        action = agent.select_action(obs, training=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        steps += 1
        frames.append(env.render())
        if terminated or truncated:
            break
    env.close()

    if len(frames) > 4:
        indices = np.linspace(0, len(frames) - 1, 4).astype(int)
        frames = [frames[i] for i in indices]
    plot_frames(
        frames,
        title=f"A2C LunarLander demo (steps={steps}, return={total_reward:.0f})",
        save_path=BASE_DIR / "logs" / "exp05_a2c_lunarlander_demo.png",
    )
    print(f"[Demo] 评估演示回合奖励 {total_reward:.0f}，步数 {steps}")


def run_human_demo(agent: A2CAgent, seed: int = 3_000_000) -> None:
    """本地桌面环境下的动态渲染演示，失败时退回关键帧拼图。"""
    try:
        env = gym.make("LunarLander-v3", continuous=True, render_mode="human")
    except Exception as exc:  # 无显示器等环境下退回 rgb_array
        print(f"[Demo] human 渲染不可用（{exc}），改用关键帧拼图")
        run_rgb_demo(agent, seed=seed)
        return

    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    for _ in range(1000):
        action = agent.select_action(obs, training=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        time.sleep(0.02)
        if terminated or truncated:
            break
    env.close()
    print(f"[Demo] 动态演示结束，累计奖励 {total_reward:.0f}")


def build_agent(env: gym.Env, seed: int) -> A2CAgent:
    return A2CAgent(
        obs_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        gamma=0.99,
        lr=7e-4,
        n_step=32,
        entropy_coef=0.01,
        critic_coef=0.5,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第5章：优势演员-评论家 A2C (LunarLander-v3, continuous)"
    )
    parser.add_argument("--episodes", type=int, default=6000, help="训练回合数")
    parser.add_argument("--max-steps", type=int, default=1000, help="单回合最大步数")
    parser.add_argument("--eval-episodes", type=int, default=20, help="评估回合数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--render-mode",
        choices=["none", "rgb", "human"],
        default="none",
        help="训练后演示模式：rgb 关键帧拼图（无头安全）/ human 图形窗口（本地）",
    )
    args = parser.parse_args()

    env = gym.make("LunarLander-v3", continuous=True)
    tag = "exp05_a2c_lunarlander"

    agent = build_agent(env, seed=args.seed)
    trainer = StepTrainer(
        env=env,
        agent=agent,
        episodes=args.episodes,
        max_steps=args.max_steps,
        window=50,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        eval_seed=args.seed + 1_000_000,
        log_dir=BASE_DIR / "logs",
        tag=tag,
    )

    df = trainer.train()
    plot_rewards(
        df,
        env_name="LunarLander-v3 (continuous)",
        algo_name="A2C (n-step advantage)",
        save_path=BASE_DIR / "logs" / f"{tag}_reward.png",
        window=50,
        reference=200.0,
    )
    trainer.evaluate()
    agent.save(str(BASE_DIR / "logs" / f"{tag}.pt"))

    if args.render_mode == "rgb":
        run_rgb_demo(agent)
    elif args.render_mode == "human":
        run_human_demo(agent)

    env.close()


if __name__ == "__main__":
    main()
