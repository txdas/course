from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import gymnasium as gym
import pandas as pd
from tqdm import tqdm

from .base_agent import BaseAgent


class Trainer(ABC):
    """训练器基类：统一日志、滑动平均、CSV 保存与训练后评估。"""

    def __init__(
        self,
        env: gym.Env,
        agent: BaseAgent,
        episodes: int,
        max_steps: int = 100,
        window: int = 100,
        eval_episodes: int = 20,
        seed: int = 0,
        eval_seed: int = 1_000_000,
        log_dir: str = "logs",
        tag: str = "run",
    ) -> None:
        self.env = env
        self.agent = agent
        self.episodes = episodes
        self.max_steps = max_steps
        self.window = window
        self.eval_episodes = eval_episodes
        self.seed = seed
        self.eval_seed = eval_seed
        self.log_dir = Path(log_dir)
        self.tag = tag
        self._final_train_avg: Optional[float] = None
        self.total_steps = 0

    @abstractmethod
    def train(self) -> pd.DataFrame:
        """运行训练循环，返回逐回合日志。"""

    def _log_episode(
        self,
        rows: list[Dict[str, Any]],
        recent: Deque[float],
        pbar: tqdm,
        episode: int,
        ep_return: float,
        steps: int,
        stats: Dict[str, float],
    ) -> None:
        recent.append(ep_return)
        self.total_steps += steps
        moving_avg = sum(recent) / len(recent)
        row: Dict[str, Any] = {
            "episode": episode,
            "reward": ep_return,
            "moving_avg_reward": moving_avg,
            "episode_len": steps,
        }
        row.update(stats)
        rows.append(row)

        postfix = {
            "ret": f"{ep_return:.1f}",
            "avg": f"{moving_avg:.3f}",
            "steps": self.total_steps,
            "len": steps,
        }
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                postfix[key] = f"{value:.4g}"
        pbar.set_postfix(postfix)

    def _save_train_log(self, rows: list[Dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.log_dir / f"{self.tag}_train.csv"
        df.to_csv(csv_path, index=False)
        self._final_train_avg = float(df["reward"].tail(self.window).mean())
        print(f"\n[Train] 日志已保存: {csv_path}")
        print(
            f"[Train] 末 {self.window} 回合平均奖励: "
            f"{self._final_train_avg:.4f}"
        )
        return df

    def evaluate(self, episodes: Optional[int] = None) -> pd.DataFrame:
        """关闭探索，在独立测试种子上评估策略并打印汇总指标。"""
        n = episodes or self.eval_episodes
        rows: list[Dict[str, Any]] = []

        for ep in tqdm(range(1, n + 1), desc=f"Eval {self.tag}"):
            obs, _ = self.env.reset(seed=self.eval_seed + ep)
            ep_return = 0.0
            steps = 0
            while steps < self.max_steps:
                action = self.agent.select_action(obs, training=False)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                ep_return += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            rows.append(
                {"eval_episode": ep, "eval_reward": ep_return, "eval_len": steps}
            )

        df = pd.DataFrame(rows)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.log_dir / f"{self.tag}_eval.csv"
        df.to_csv(csv_path, index=False)

        mean, std = df["eval_reward"].mean(), df["eval_reward"].std()
        avg_len = df["eval_len"].mean()
        print(f"\n[Eval] 日志已保存: {csv_path}")
        print(f"[Eval] 回合数: {n}")
        print(f"[Eval] 平均奖励: {mean:.4f} | 奖励标准差: {std:.4f} | 平均回合步数: {avg_len:.2f}")
        if self._final_train_avg is not None:
            print(
                f"[Eval] 对照训练末 {self.window} 回合平均奖励: "
                f"{self._final_train_avg:.4f} (差值 {mean - self._final_train_avg:+.4f})"
            )
        return df


class EpisodeTrainer(Trainer):
    """整回合采样后更新一次，适用于 MC、REINFORCE 等回合制算法。"""

    def train(self) -> pd.DataFrame:
        rows: list[Dict[str, Any]] = []
        recent: Deque[float] = deque(maxlen=self.window)
        pbar = tqdm(range(1, self.episodes + 1), desc=f"Train {self.tag}")

        for episode in pbar:
            obs, _ = self.env.reset(seed=self.seed + episode)
            trajectory: list[tuple[Any, Any, float]] = []
            ep_return = 0.0
            steps = 0

            for step in range(1, self.max_steps + 1):
                action = self.agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                # (s_t, a_t, r_{t+1})
                trajectory.append((obs, action, reward))
                ep_return += float(reward)
                steps = step
                obs = next_obs
                if terminated or truncated:
                    break

            stats = self.agent.update(
                {"trajectory": trajectory, "episode": episode}
            )
            self._log_episode(rows, recent, pbar, episode, ep_return, steps, stats)

        return self._save_train_log(rows)


class StepTrainer(Trainer):
    """每交互一步即调用 update，适用于 SARSA、Q-Learning、DQN 等算法。"""

    def train(self) -> pd.DataFrame:
        rows: list[Dict[str, Any]] = []
        recent: Deque[float] = deque(maxlen=self.window)
        pbar = tqdm(range(1, self.episodes + 1), desc=f"Train {self.tag}")

        for episode in pbar:
            obs, _ = self.env.reset(seed=self.seed + episode)
            ep_return = 0.0
            steps = 0
            stats_sum: Dict[str, float] = {}
            stats_count: Dict[str, int] = {}
            action = self.agent.select_action(obs, training=True)

            for step in range(1, self.max_steps + 1):
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = bool(terminated or truncated or step == self.max_steps)
                ep_return += float(reward)
                steps = step

                # 预选下一步动作：既作为 SARSA 的 next_action，也直接用于下一步交互
                next_action = (
                    None
                    if done
                    else self.agent.select_action(next_obs, training=True)
                )
                step_stats = self.agent.update(
                    {
                        "obs": obs,
                        "action": action,
                        "reward": reward,
                        "next_obs": next_obs,
                        "next_action": next_action,
                        "done": done,
                    }
                )
                for key, value in step_stats.items():
                    if isinstance(value, (int, float)):
                        stats_sum[key] = stats_sum.get(key, 0.0) + float(value)
                        stats_count[key] = stats_count.get(key, 0) + 1

                action = next_action
                obs = next_obs
                if terminated or truncated:
                    break

            stats = {
                key: stats_sum[key] / stats_count[key]
                for key in stats_sum
                if stats_count[key] > 0
            }
            self._log_episode(rows, recent, pbar, episode, ep_return, steps, stats)

        return self._save_train_log(rows)


class RolloutTrainer(Trainer):
    """固定步数 rollout 更新一次，适用于 PPO 等大批量复用算法。

    rollout 可跨回合累积；每次更新向智能体传入
    ``{"rollout": [(obs, action, reward, next_obs, done), ...]}``。
    """

    def __init__(self, *args: Any, rollout_steps: int = 2000, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.rollout_steps = rollout_steps
        self.updates = 0

    def train(self) -> pd.DataFrame:
        rows: list[Dict[str, Any]] = []
        recent: Deque[float] = deque(maxlen=self.window)
        pbar = tqdm(total=self.episodes, desc=f"Train {self.tag}")

        episode = 0
        obs, _ = self.env.reset(seed=self.seed + 1)
        ep_return = 0.0
        ep_len = 0
        rollout: list[tuple[Any, Any, float, Any, bool]] = []
        stats: Dict[str, float] = {}

        while episode < self.episodes:
            action = self.agent.select_action(obs, training=True)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = bool(terminated or truncated)
            ep_return += float(reward)
            ep_len += 1
            rollout.append((obs, action, float(reward), next_obs, done))
            obs = next_obs

            if done:
                episode += 1
                if len(rollout) >= self.rollout_steps or episode >= self.episodes:
                    stats = self.agent.update({"rollout": rollout})
                    self.updates += 1
                    rollout = []
                self._log_episode(
                    rows, recent, pbar, episode, ep_return, ep_len, stats
                )
                pbar.update(1)
                ep_return, ep_len = 0.0, 0
                if episode < self.episodes:
                    obs, _ = self.env.reset(seed=self.seed + episode + 1)
                continue

            if len(rollout) >= self.rollout_steps:
                stats = self.agent.update({"rollout": rollout})
                self.updates += 1
                rollout = []

        if rollout:
            self.agent.update({"rollout": rollout})
            self.updates += 1

        pbar.close()
        return self._save_train_log(rows)
