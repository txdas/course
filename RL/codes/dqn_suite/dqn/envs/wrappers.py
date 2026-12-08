"""通用环境包装器。全部只依赖 gymnasium + numpy(不需要 opencv)。"""
import itertools
from collections import deque

import gymnasium as gym
import numpy as np


class ActionRepeat(gym.Wrapper):
    """同一动作重复 k 步,奖励累加;中途结束则提前返回。"""

    def __init__(self, env, repeat: int):
        super().__init__(env)
        assert repeat >= 1
        self.repeat = repeat

    def step(self, action):
        total = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += reward
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


class GrayCrop(gym.ObservationWrapper):
    """RGB 图像 -> 灰度 uint8,并裁剪出 [top:bottom, left:right]。

    CarRacing-v3 的观测是 96x96x3,底部 12 行是仪表盘(速度/ABS/方向盘),
    默认裁剪 [:84, 6:90] 得到 84x84:去掉仪表盘,且无需缩放(不依赖 opencv)。
    """

    def __init__(self, env, top=0, bottom=84, left=6, right=90):
        super().__init__(env)
        self.box = (top, bottom, left, right)
        h, w = bottom - top, right - left
        self.observation_space = gym.spaces.Box(0, 255, (h, w), dtype=np.uint8)
        self._w = np.array([0.299, 0.587, 0.114], dtype=np.float32)

    def observation(self, obs):
        t, b, l, r = self.box
        gray = obs[t:b, l:r].astype(np.float32) @ self._w
        return gray.astype(np.uint8)


class FrameStack(gym.Wrapper):
    """把最近 k 帧在通道维堆叠:(H, W) -> (k, H, W),返回 uint8 ndarray。"""

    def __init__(self, env, k: int):
        super().__init__(env)
        self.k = k
        h, w = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (k, h, w), dtype=np.uint8)
        self.frames = deque(maxlen=k)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._obs(), reward, terminated, truncated, info

    def _obs(self):
        return np.stack(self.frames, axis=0)


class DiscretizeAction(gym.ActionWrapper):
    """把连续动作空间 Box(dim,) 离散化为 Discrete(bins**dim)。

    每一维取 linspace(low, high, bins) 的 bins 个值,所有维度做笛卡尔积。
    例如 BipedalWalker(dim=4, bins=3):每个关节 ∈ {-1, 0, +1},共 81 个动作。
    注意动作数随维度指数增长;bins>=5 时 BipedalWalker 有 625 个动作,通常不可取。
    """

    def __init__(self, env, bins: int = 3):
        super().__init__(env)
        space = env.action_space
        assert isinstance(space, gym.spaces.Box) and len(space.shape) == 1, "仅支持一维 Box 动作空间"
        axes = [np.linspace(lo, hi, bins) for lo, hi in zip(space.low, space.high)]
        self.table = np.array(list(itertools.product(*axes)), dtype=np.float32)   # (bins**dim, dim)
        self.action_space = gym.spaces.Discrete(len(self.table))

    def action(self, act):
        return self.table[int(act)]
