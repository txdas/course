import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.base_agent import BaseAgent
from core.plotter import plot_rewards
from core.trainer import EpisodeTrainer

BASE_DIR = Path(__file__).resolve().parent.parent


class MCControlAgent(BaseAgent):
    """首次访问蒙特卡洛控制（ε-贪心），Q(s,a) 采用增量样本均值更新。"""

    def __init__(
        self,
        n_actions: int = 2,
        gamma: float = 1.0,
        epsilon: float = 0.3,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.99997,
        first_visit: bool = True,
        seed: int = 0,
    ) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.first_visit = first_visit
        self.rng = np.random.default_rng(seed)
        self.Q: Dict[Any, np.ndarray] = {}
        self.N: Dict[Any, np.ndarray] = {}

    def _q_values(self, obs: Any) -> np.ndarray:
        if obs not in self.Q:
            self.Q[obs] = np.zeros(self.n_actions)
            self.N[obs] = np.zeros(self.n_actions)
        return self.Q[obs]

    def select_action(self, obs: Any, training: bool = True) -> int:
        q_values = self._q_values(obs)
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(q_values))

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        trajectory = batch["trajectory"]
        G = 0.0
        visited = set()

        for obs, action, reward in reversed(trajectory):
            G = float(reward) + self.gamma * G
            key = (obs, action)
            if self.first_visit and key in visited:
                continue
            visited.add(key)

            q_values = self._q_values(obs)
            self.N[obs][action] += 1
            q_values[action] += (G - q_values[action]) / self.N[obs][action]

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return {"epsilon": self.epsilon, "q_states": len(self.Q)}


def run_text_demo(agent: MCControlAgent, episodes: int = 3, seed: int = 2_000_000) -> None:
    """Blackjack 不支持图形渲染，用逐状态文本演示策略的实际运行过程。"""
    env = gym.make("Blackjack-v1", sab=True, render_mode="human")
    action_names = {0: "Stick", 1: "Hit"}
    for i in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + i)
        print(f"\n--- Demo {i}: player={obs[0]}, dealer={obs[1]}, usable_ace={obs[2]}")
        while True:
            action = agent.select_action(obs, training=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            print(
                f"  {action_names[action]:<5} -> player={obs[0]}, "
                f"dealer={obs[1]}, usable_ace={obs[2]}, reward={reward}"
            )
            if terminated or truncated:
                break
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="第1章：蒙特卡洛控制 (Blackjack-v1)")
    parser.add_argument("--episodes", type=int, default=100_000, help="训练回合数")
    parser.add_argument("--eval-episodes", type=int, default=1_000, help="评估回合数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--render", action="store_true", help="训练后运行文本演示")
    args = parser.parse_args()

    env = gym.make("Blackjack-v1", sab=True)
    agent = MCControlAgent(seed=args.seed)
    trainer = EpisodeTrainer(
        env=env,
        agent=agent,
        episodes=args.episodes,
        max_steps=100,
        window=1000,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        eval_seed=args.seed + 1_000_000,
        log_dir=BASE_DIR / "logs",
        tag="exp01_mc_blackjack",
    )

    df = trainer.train()
    plot_rewards(
        df,
        env_name="Blackjack-v1",
        algo_name="Monte Carlo Control (First-Visit, ε-greedy)",
        save_path=BASE_DIR / "logs" / "exp01_mc_blackjack_reward.png",
        window=1000,
    )
    trainer.evaluate()

    if args.render:
        run_text_demo(agent)

    env.close()


if __name__ == "__main__":
    main()
