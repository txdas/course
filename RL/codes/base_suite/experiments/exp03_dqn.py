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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.base_agent import BaseAgent
from core.plotter import plot_comparison, plot_frames, plot_rewards
from core.trainer import StepTrainer

BASE_DIR = Path(__file__).resolve().parent.parent


class ReplayBuffer:
    """固定容量的循环经验回放池。"""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, batch_size)
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "dones": self.dones[idx],
        }


class QNetwork(nn.Module):
    """CartPole 状态向量到各离散动作 Q 值的多层感知机。"""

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


class DQNAgent(BaseAgent):
    """DQN：经验回放 + 目标网络 + ε-贪心 + Smooth L1 Loss。"""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 5e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_size: int = 10_000,
        learning_starts: int = 500,
        target_update: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 8_000,
        use_target_network: bool = True,
        seed: int = 0,
        device: Optional[str] = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_update = target_update
        self.use_target_network = use_target_network
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon = epsilon_start
        self.steps = 0
        self.update_count = 0
        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed)
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.policy_net = QNetwork(obs_dim, n_actions, hidden_dim).to(self.device)
        self.target_net = QNetwork(obs_dim, n_actions, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed=seed)

    def select_action(self, obs: Any, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            state = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            q_values = self.policy_net(state.unsqueeze(0))
        return int(q_values.argmax(dim=1).item())

    def _decay_epsilon(self) -> None:
        progress = min(1.0, self.steps / self.epsilon_decay_steps)
        self.epsilon = self.epsilon_start - (
            self.epsilon_start - self.epsilon_end
        ) * progress

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self.buffer.add(
            np.asarray(batch["obs"], dtype=np.float32),
            int(batch["action"]),
            float(batch["reward"]),
            np.asarray(batch["next_obs"], dtype=np.float32),
            bool(batch["done"]),
        )
        self.steps += 1
        self._decay_epsilon()

        if self.buffer.size < self.learning_starts:
            return {"epsilon": self.epsilon, "buffer_size": self.buffer.size}

        samples = self.buffer.sample(self.batch_size)
        states = torch.as_tensor(samples["states"], device=self.device)
        actions = torch.as_tensor(samples["actions"], device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(samples["rewards"], device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(samples["next_states"], device=self.device)
        dones = torch.as_tensor(samples["dones"], device=self.device).unsqueeze(1)

        q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            bootstrap_net = self.target_net if self.use_target_network else self.policy_net
            max_next_q = bootstrap_net(next_states).max(dim=1, keepdim=True)[0]
            targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_count += 1
        if (
            self.use_target_network
            and self.update_count % self.target_update == 0
        ):
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return {
            "epsilon": self.epsilon,
            "td_loss": float(loss.item()),
            "q_mean": float(q_values.mean().item()),
            "buffer_size": self.buffer.size,
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps": self.steps,
            },
            path,
        )
        print(f"[Save] 模型权重已保存: {path}")

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = float(checkpoint["epsilon"])
        self.steps = int(checkpoint["steps"])
        print(f"[Load] 模型权重已加载: {path}")


def run_rgb_demo(
    agent: DQNAgent, seed: int = 3_000_000, max_steps: int = 500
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
        title=f"DQN CartPole demo (steps={steps}, return={total_reward:.0f})",
        save_path=BASE_DIR / "logs" / "exp03_dqn_cartpole_demo.png",
    )
    print(f"[Demo] 评估演示回合奖励 {total_reward:.0f}，步数 {steps}")


def run_human_demo(agent: DQNAgent, seed: int = 3_000_000) -> None:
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
    env: gym.Env, seed: int, use_target_network: bool = True
) -> DQNAgent:
    return DQNAgent(
        obs_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        gamma=0.99,
        lr=5e-4,
        batch_size=64,
        buffer_size=10_000,
        learning_starts=500,
        target_update=100,
        epsilon_end=0.1,
        epsilon_decay_steps=8_000,
        use_target_network=use_target_network,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第3章：深度 Q 网络 DQN (CartPole-v1)"
    )
    parser.add_argument("--episodes", type=int, default=500, help="训练回合数")
    parser.add_argument("--max-steps", type=int, default=500, help="单回合最大步数")
    parser.add_argument("--eval-episodes", type=int, default=20, help="评估回合数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="附加运行一组去除目标网络的消融实验并绘制对比曲线",
    )
    parser.add_argument(
        "--render-mode",
        choices=["none", "rgb", "human"],
        default="none",
        help="训练后演示模式：rgb 关键帧拼图（无头安全）/ human 图形窗口（本地）",
    )
    args = parser.parse_args()

    env = gym.make("CartPole-v1")
    tag = "exp03_dqn_cartpole"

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
        env_name="CartPole-v1",
        algo_name="DQN (Replay Buffer + Target Network)",
        save_path=BASE_DIR / "logs" / f"{tag}_reward.png",
        window=50,
        reference=475.0,
    )
    trainer.evaluate()
    agent.save(str(BASE_DIR / "logs" / f"{tag}.pt"))

    if args.ablation:
        ablation_agent = build_agent(
            env, seed=args.seed, use_target_network=False
        )
        ablation_trainer = StepTrainer(
            env=env,
            agent=ablation_agent,
            episodes=args.episodes,
            max_steps=args.max_steps,
            window=50,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            eval_seed=args.seed + 1_000_000,
            log_dir=BASE_DIR / "logs",
            tag=f"{tag}_no_target",
        )
        ablation_df = ablation_trainer.train()
        plot_comparison(
            [("DQN", df), ("DQN w/o target net", ablation_df)],
            env_name="CartPole-v1",
            save_path=BASE_DIR / "logs" / "exp03_dqn_cartpole_ablation.png",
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
