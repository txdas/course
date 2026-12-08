import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.base_agent import BaseAgent
from core.plotter import plot_comparison
from core.trainer import StepTrainer

BASE_DIR = Path(__file__).resolve().parent.parent
ACTION_ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}


class TabularAgent(BaseAgent):
    """共享 Q ∈ R^{n_states × n_actions} 表格与 ε-贪心动作选择。"""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.5,
        gamma: float = 1.0,
        epsilon: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((n_states, n_actions))

    def select_action(self, obs: Any, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_values = self.Q[int(obs)]
        best = np.flatnonzero(q_values == q_values.max())
        return int(self.rng.choice(best))

    def _td_update(
        self, obs: int, action: int, reward: float, bootstrap: float
    ) -> float:
        target = float(reward) + self.gamma * bootstrap
        td_error = target - self.Q[obs, action]
        self.Q[obs, action] += self.alpha * td_error
        return float(td_error)


class SARSAAgent(TabularAgent):
    """同策略 SARSA：Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]。"""

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        next_action = batch["next_action"]
        bootstrap = (
            0.0
            if batch["done"] or next_action is None
            else self.Q[int(batch["next_obs"]), int(next_action)]
        )
        td_error = self._td_update(
            int(batch["obs"]),
            int(batch["action"]),
            batch["reward"],
            bootstrap,
        )
        return {"td_error": abs(td_error), "epsilon": self.epsilon}


class QLearningAgent(TabularAgent):
    """异策略 Q-Learning：Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]。"""

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        bootstrap = (
            0.0
            if batch["done"]
            else float(self.Q[int(batch["next_obs"])].max())
        )
        td_error = self._td_update(
            int(batch["obs"]),
            int(batch["action"]),
            batch["reward"],
            bootstrap,
        )
        return {"td_error": abs(td_error), "epsilon": self.epsilon}


def greedy_rollout(
    agent: BaseAgent, env: gym.Env, seed: int, max_steps: int = 200
) -> tuple[list[int], float, list[str]]:
    """无探索地跑一条贪心轨迹，返回状态序列、累计奖励与动作序列。"""
    obs, _ = env.reset(seed=seed)
    states = [int(obs)]
    actions: list[str] = []
    total_reward = 0.0
    for _ in range(max_steps):
        action = agent.select_action(obs, training=False)
        actions.append(ACTION_ARROWS[action])
        obs, reward, terminated, truncated, _ = env.step(action)
        states.append(int(obs))
        total_reward += float(reward)
        if terminated or truncated:
            break
    return states, total_reward, actions


def run_render_demo(
    agents: dict[str, BaseAgent],
    mode: str = "ansi",
    seed: int = 3_000_000,
    delay: float = 0.15,
) -> None:
    """演示两种策略的实际走位。human 用于本地桌面，ansi 用于无头环境。"""
    if mode == "human":
        try:
            env = gym.make("CliffWalking-v1", render_mode="human")
        except Exception as exc:  # 无显示器等环境下退回 ANSI 文本
            print(f"[Demo] human 渲染不可用（{exc}），改用 ANSI 文本输出")
            mode = "ansi"
        else:
            for name, agent in agents.items():
                print(f"\n[Demo] {name} 贪心路径演示")
                obs, _ = env.reset(seed=seed)
                env.render()
                for _ in range(200):
                    action = agent.select_action(obs, training=False)
                    obs, _, terminated, truncated, _ = env.step(action)
                    env.render()
                    time.sleep(delay)
                    if terminated or truncated:
                        break
            env.close()
            return

    env = gym.make("CliffWalking-v1", render_mode="ansi")
    for name, agent in agents.items():
        obs, _ = env.reset(seed=seed)
        for _ in range(200):
            action = agent.select_action(obs, training=False)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        print(f"\n[Demo] {name} 最终网格：")
        print(env.render())
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="第2章：时序差分学习 SARSA vs Q-Learning (CliffWalking-v1)"
    )
    parser.add_argument("--episodes", type=int, default=1_000, help="每个算法的训练回合数")
    parser.add_argument("--eval-episodes", type=int, default=20, help="评估回合数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--render-mode",
        choices=["none", "ansi", "human"],
        default="none",
        help="训练后演示模式：ansi 文本（无头安全）/ human 图形窗口（本地）",
    )
    args = parser.parse_args()

    env = gym.make("CliffWalking-v1")
    common = dict(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        alpha=0.5,
        gamma=1.0,
        epsilon=0.1,
        seed=args.seed,
    )
    agents: dict[str, BaseAgent] = {
        "SARSA": SARSAAgent(**common),
        "Q-Learning": QLearningAgent(**common),
    }

    frames = []
    trainers: dict[str, StepTrainer] = {}
    for name, agent in agents.items():
        tag = f"exp02_{name.lower().replace('-', '')}_cliffwalking"
        trainer = StepTrainer(
            env=env,
            agent=agent,
            episodes=args.episodes,
            max_steps=200,
            window=50,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            eval_seed=args.seed + 1_000_000,
            log_dir=BASE_DIR / "logs",
            tag=tag,
        )
        trainers[name] = trainer
        frames.append((name, trainer.train()))

    plot_comparison(
        frames,
        env_name="CliffWalking-v1",
        save_path=BASE_DIR / "logs" / "exp02_td_cliffwalking_comparison.png",
        window=50,
    )

    for name, trainer in trainers.items():
        agent = agents[name]
        trainer.evaluate()
        states, total, actions = greedy_rollout(agent, env, seed=args.seed + 2_000_000)
        print(
            f"[Path] {name}: 长度 {len(actions)}，累计奖励 {total:.0f}，"
            f"动作 {' '.join(actions)}"
        )
        print(f"[Path] {name}: 状态 {states}")

    if args.render_mode != "none":
        run_render_demo(agents, mode=args.render_mode)

    env.close()


if __name__ == "__main__":
    main()
