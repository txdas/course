import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.base_agent import BaseAgent
from core.plotter import plot_comparison, plot_frames, plot_rewards
from core.trainer import EpisodeTrainer

BASE_DIR = Path(__file__).resolve().parent.parent


class PolicyNetwork(nn.Module):
    """CartPole 状态向量到各离散动作 logits 的策略网络。"""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class REINFORCEAgent(BaseAgent):
    """REINFORCE：蒙特卡洛策略梯度 + 折扣回报标准化（Baseline 降方差）。"""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 1e-2,
        gamma: float = 0.99,
        normalize_returns: bool = True,
        seed: int = 0,
        device: Optional[str] = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.normalize_returns = normalize_returns

        torch.manual_seed(seed)
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.policy_net = PolicyNetwork(obs_dim, n_actions, hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.log_probs: List[torch.Tensor] = []
        self.entropies: List[torch.Tensor] = []

    def select_action(self, obs: Any, training: bool = True) -> int:
        state = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits = self.policy_net(state.unsqueeze(0))
        if not training:
            with torch.no_grad():
                return int(logits.argmax(dim=1).item())

        dist = Categorical(logits=logits)
        action = dist.sample()
        # 保留计算图，供整回合结束后的策略梯度反传
        self.log_probs.append(dist.log_prob(action).squeeze(0))
        self.entropies.append(dist.entropy().detach())
        return int(action.item())

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        trajectory = batch["trajectory"]
        rewards = [float(step[2]) for step in trajectory]
        if len(self.log_probs) != len(rewards):
            raise RuntimeError(
                f"log_prob 数量({len(self.log_probs)}) 与轨迹长度({len(rewards)}) 不一致"
            )

        returns = np.zeros(len(rewards), dtype=np.float32)
        running = 0.0
        # 从后向前累计折扣回报 G_t = r_{t+1} + γ G_{t+1}
        for t in reversed(range(len(rewards))):
            running = rewards[t] + self.gamma * running
            returns[t] = running

        return_tensor = torch.as_tensor(returns, device=self.device)
        if self.normalize_returns and len(returns) > 1:
            return_tensor = (return_tensor - return_tensor.mean()) / (
                return_tensor.std(unbiased=False) + 1e-8
            )

        log_probs = torch.stack(self.log_probs)
        loss = -(log_probs * return_tensor).mean()
        entropy = torch.stack(self.entropies).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.log_probs.clear()
        self.entropies.clear()

        return {"policy_loss": float(loss.item()), "entropy": float(entropy.item())}

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )
        print(f"[Save] 模型权重已保存: {path}")

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"[Load] 模型权重已加载: {path}")


def run_rgb_demo(
    agent: REINFORCEAgent, seed: int = 3_000_000, max_steps: int = 500
) -> None:
    """无头环境下采集关键帧并保存为拼图。"""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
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
        title=f"REINFORCE CartPole demo (steps={steps}, return={total_reward:.0f})",
        save_path=BASE_DIR / "logs" / "exp04_reinforce_cartpole_demo.png",
    )
    print(f"[Demo] 评估演示回合奖励 {total_reward:.0f}，步数 {steps}")


def run_human_demo(agent: REINFORCEAgent, seed: int = 3_000_000) -> None:
    """本地桌面环境下的动态渲染演示，失败时退回关键帧拼图。"""
    try:
        env = gym.make("CartPole-v1", render_mode="human")
    except Exception as exc:  # 无显示器等环境下退回 rgb_array
        print(f"[Demo] human 渲染不可用（{exc}），改用关键帧拼图")
        run_rgb_demo(agent, seed=seed)
        return

    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    for _ in range(500):
        action = agent.select_action(obs, training=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        time.sleep(0.02)
        if terminated or truncated:
            break
    env.close()
    print(f"[Demo] 动态演示结束，累计奖励 {total_reward:.0f}")


def build_agent(
    env: gym.Env, seed: int, normalize_returns: bool = True
) -> REINFORCEAgent:
    return REINFORCEAgent(
        obs_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        gamma=0.99,
        lr=1e-2,
        normalize_returns=normalize_returns,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第4章：策略梯度 REINFORCE (CartPole-v1)"
    )
    parser.add_argument("--episodes", type=int, default=800, help="训练回合数")
    parser.add_argument("--max-steps", type=int, default=500, help="单回合最大步数")
    parser.add_argument("--eval-episodes", type=int, default=20, help="评估回合数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="附加运行一组不做回报标准化的消融实验并绘制对比曲线",
    )
    parser.add_argument(
        "--render-mode",
        choices=["none", "rgb", "human"],
        default="none",
        help="训练后演示模式：rgb 关键帧拼图（无头安全）/ human 图形窗口（本地）",
    )
    args = parser.parse_args()

    env = gym.make("CartPole-v1")
    tag = "exp04_reinforce_cartpole"

    agent = build_agent(env, seed=args.seed)
    trainer = EpisodeTrainer(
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
        env_name="CartPole-v1",
        algo_name="REINFORCE (Normalized Returns)",
        save_path=BASE_DIR / "logs" / f"{tag}_reward.png",
        window=50,
        reference=475.0,
    )
    trainer.evaluate()
    agent.save(str(BASE_DIR / "logs" / f"{tag}.pt"))

    if args.ablation:
        ablation_agent = build_agent(env, seed=args.seed, normalize_returns=False)
        ablation_trainer = EpisodeTrainer(
            env=env,
            agent=ablation_agent,
            episodes=args.episodes,
            max_steps=args.max_steps,
            window=50,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            eval_seed=args.seed + 1_000_000,
            log_dir=BASE_DIR / "logs",
            tag=f"{tag}_no_norm",
        )
        ablation_df = ablation_trainer.train()
        plot_comparison(
            [("REINFORCE", df), ("REINFORCE w/o normalization", ablation_df)],
            env_name="CartPole-v1",
            save_path=BASE_DIR / "logs" / "exp04_reinforce_cartpole_ablation.png",
            window=50,
        )
        ablation_trainer.evaluate()

    if args.render_mode == "rgb":
        run_rgb_demo(agent)
    elif args.render_mode == "human":
        run_human_demo(agent)

    env.close()


if __name__ == "__main__":
    main()
