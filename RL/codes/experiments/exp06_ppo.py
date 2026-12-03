import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.base_agent import BaseAgent
from core.plotter import plot_frames, plot_rewards
from core.trainer import RolloutTrainer

BASE_DIR = Path(__file__).resolve().parent.parent


class ActorCritic(nn.Module):
    """共享特征层的连续控制 Actor-Critic 网络。"""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        action_limit: float = 1.0,
    ) -> None:
        super().__init__()
        self.action_limit = action_limit
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(obs)
        # tanh 缩放到环境动作边界 [-2, 2]，避免均值发散
        mu = self.action_limit * torch.tanh(self.mu_head(features))
        # 限制 σ ∈ [0.22, 1.65]，保持探索且避免 log_prob 数值爆炸
        std = self.log_std.clamp(-1.5, 0.5).exp().expand_as(mu)
        value = self.value_head(features).squeeze(-1)
        return mu, std, value


class PPOAgent(BaseAgent):
    """PPO：固定步数 rollout + GAE + 重要性采样比率裁剪 + 多 epoch 复用。"""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        epochs: int = 10,
        minibatch_size: int = 64,
        reward_scale: float = 0.1,
        max_grad_norm: float = 0.5,
        action_limit: float = 1.0,
        seed: int = 0,
        device: Optional[str] = None,
    ) -> None:
        self.action_limit = action_limit
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.reward_scale = reward_scale
        self.max_grad_norm = max_grad_norm

        torch.manual_seed(seed)
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.net = ActorCritic(obs_dim, action_dim, hidden_dim, action_limit).to(
            self.device
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    def select_action(self, obs: Any, training: bool = True) -> np.ndarray:
        state = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            mu, std, _ = self.net(state.unsqueeze(0))
            action = Normal(mu, std).sample() if training else mu
        return (
            action.squeeze(0).clamp(-self.action_limit, self.action_limit).cpu().numpy()
        )

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        rollout = batch["rollout"]
        length = len(rollout)

        obs = torch.as_tensor(
            np.stack([t[0] for t in rollout]), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            np.stack([t[1] for t in rollout]), dtype=torch.float32, device=self.device
        )
        rewards = torch.as_tensor(
            [t[2] * self.reward_scale for t in rollout],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.as_tensor(
            [float(t[4]) for t in rollout], dtype=torch.float32, device=self.device
        )
        next_obs_last = torch.as_tensor(
            rollout[-1][3], dtype=torch.float32, device=self.device
        )
        last_done = bool(rollout[-1][4])

        # 当前参数即 rollout 期间的旧策略，可据此得到 log_prob_old
        with torch.no_grad():
            mu, std, values = self.net(obs)
            old_log_probs = Normal(mu, std).log_prob(actions).sum(-1)
            bootstrap = (
                0.0
                if last_done
                else float(self.net(next_obs_last.unsqueeze(0))[2].item())
            )

        # GAE：δ_t = r_t + γV(s_{t+1}) - V(s_t)，Â_t = δ_t + γλ(1-done)Â_{t+1}
        advantages = torch.zeros(length, device=self.device)
        last_gae = torch.zeros((), device=self.device)
        for t in reversed(range(length)):
            if t == length - 1:
                non_terminal = 0.0 if last_done else 1.0
                next_value = bootstrap
            else:
                non_terminal = 1.0 - float(dones[t].item())
                next_value = float(values[t + 1].item())
            delta = (
                rewards[t]
                + self.gamma * next_value * non_terminal
                - values[t]
            )
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "clip_fraction": 0.0}
        n_updates = 0
        for _ in range(self.epochs):
            perm = torch.randperm(length, device=self.device)
            for start in range(0, length, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                mu, std, values_new = self.net(obs[idx])
                dist = Normal(mu, std)
                log_probs = dist.log_prob(actions[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                ratio = (log_probs - old_log_probs[idx]).exp()
                mb_adv = advantages[idx]
                # L_CLIP = E[min(r·Â, clip(r, 1-ε, 1+ε)·Â)]
                policy_loss = -torch.min(
                    ratio * mb_adv,
                    ratio.clamp(1.0 - self.clip_coef, 1.0 + self.clip_coef) * mb_adv,
                ).mean()
                critic_loss = F.mse_loss(values_new, returns[idx])
                loss = (
                    policy_loss
                    + self.value_coef * critic_loss
                    - self.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                stats["actor_loss"] += float(policy_loss.item())
                stats["critic_loss"] += float(critic_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["clip_fraction"] += float(
                    ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()
                )
                n_updates += 1

        return {key: value / n_updates for key, value in stats.items()}

    def save(self, path: str) -> None:
        torch.save(
            {"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict()},
            path,
        )
        print(f"[Save] 模型权重已保存: {path}")

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint["net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"[Load] 模型权重已加载: {path}")


def run_rgb_demo(
    agent: PPOAgent, seed: int = 3_000_000, max_steps: int = 1000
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
        title=f"PPO LunarLander demo (steps={steps}, return={total_reward:.0f})",
        save_path=BASE_DIR / "logs" / "exp06_ppo_lunarlander_demo.png",
    )
    print(f"[Demo] 评估演示回合奖励 {total_reward:.0f}，步数 {steps}")


def run_human_demo(agent: PPOAgent, seed: int = 3_000_000) -> None:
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


def build_agent(env: gym.Env, seed: int) -> PPOAgent:
    return PPOAgent(
        obs_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        gamma=0.99,
        gae_lambda=0.95,
        lr=3e-4,
        clip_coef=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        epochs=10,
        minibatch_size=64,
        reward_scale=0.1,
        action_limit=1.0,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第6章：近端策略优化 PPO (LunarLander-v3, continuous)"
    )
    parser.add_argument("--episodes", type=int, default=1000, help="训练回合数")
    parser.add_argument("--max-steps", type=int, default=1000, help="单回合最大步数")
    parser.add_argument(
        "--rollout-steps", type=int, default=2000, help="每次更新前采样的 rollout 步数"
    )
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
    tag = "exp06_ppo_lunarlander"

    agent = build_agent(env, seed=args.seed)
    trainer = RolloutTrainer(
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
        rollout_steps=args.rollout_steps,
    )

    df = trainer.train()
    plot_rewards(
        df,
        env_name="LunarLander-v3 (continuous)",
        algo_name="PPO (GAE + clipped objective)",
        save_path=BASE_DIR / "logs" / f"{tag}_reward.png",
        window=50,
        reference=200.0,
    )
    trainer.evaluate()
    agent.save(str(BASE_DIR / "logs" / f"{tag}.pt"))
    print(f"[Train] 共完成 {trainer.updates} 次 PPO 更新")

    if args.render_mode == "rgb":
        run_rgb_demo(agent)
    elif args.render_mode == "human":
        run_human_demo(agent)

    env.close()


if __name__ == "__main__":
    main()
