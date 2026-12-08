"""环境工厂 / 包装器 / 向量化环境 / 归一化。

支持: lunarlander, bipedalwalker, carracing, hopper
- 为了不依赖 gymnasium 的具体版本（autoreset 语义在 0.29 / 1.0 / 1.1 间有变化），
  这里自己实现了一个很小的同步向量化环境 `VecEnv`，并显式处理 truncation 的 bootstrap。
"""
from collections import deque

import gymnasium as gym
import numpy as np

ENV_IDS = {
    "lunarlander": "LunarLander-v3",
    "bipedalwalker": "BipedalWalker-v3",
    "carracing": "CarRacing-v3",
    "hopper": "Hopper-v5",
}
IMAGE_ENVS = {"carracing"}
OFF_POLICY_ALGOS = {"sac", "td3"}   # 仅支持连续动作


def is_image_env(name):
    return name in IMAGE_ENVS


# --------------------------------------------------------------------------- #
# 动作类型
# --------------------------------------------------------------------------- #
def resolve_continuous(name, action_type, algo):
    """决定使用连续还是离散动作。

    BipedalWalker / Hopper 只有连续动作；LunarLander / CarRacing 两种都有。
    auto: SAC/TD3 -> 连续；CarRacing -> 连续；LunarLander(A2C/PPO) -> 离散。
    """
    if name in ("bipedalwalker", "hopper"):
        if action_type == "discrete":
            raise ValueError(f"{name} 只有连续动作空间")
        return True
    if action_type == "discrete":
        if algo in OFF_POLICY_ALGOS:
            raise ValueError(f"本实现的 {algo.upper()} 仅支持连续动作")
        return False
    if action_type == "continuous":
        return True
    return algo in OFF_POLICY_ALGOS or name == "carracing"


# --------------------------------------------------------------------------- #
# CarRacing: 灰度 + 裁掉底部仪表盘 + 动作重复 + 帧堆叠
# --------------------------------------------------------------------------- #
class CarRacingObs(gym.Wrapper):
    """96x96x3 RGB -> (frame_stack, 84, 96) uint8 灰度帧栈。"""

    def __init__(self, env, frame_stack=4, action_repeat=2):
        super().__init__(env)
        self.k, self.repeat = frame_stack, action_repeat
        self.frames = deque(maxlen=frame_stack)
        self.observation_space = gym.spaces.Box(0, 255, (frame_stack, 84, 96), np.uint8)
        self._w = np.array([0.299, 0.587, 0.114], dtype=np.float32)

    def _proc(self, obs):
        # 底部 12 行是速度/ABS/方向盘仪表，对策略基本无用，裁掉
        return (obs[:84].astype(np.float32) @ self._w).astype(np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        f = self._proc(obs)
        for _ in range(self.k):
            self.frames.append(f)
        return np.stack(self.frames), info

    def step(self, action):
        total = 0.0
        for _ in range(self.repeat):
            obs, r, term, trunc, info = self.env.step(action)
            total += r
            if term or trunc:
                break
        self.frames.append(self._proc(obs))
        return np.stack(self.frames), total, term, trunc, info


def make_env(name, continuous=True, render_mode=None):
    kwargs = {}
    if name in ("lunarlander", "carracing"):
        kwargs["continuous"] = continuous
    if render_mode:
        kwargs["render_mode"] = render_mode
    ids = [ENV_IDS[name]] + (["Hopper-v4"] if name == "hopper" else [])
    env, last_err = None, None
    for env_id in ids:
        try:
            env = gym.make(env_id, **kwargs)
            break
        except Exception as e:  # 版本/依赖缺失时回退
            last_err = e
    if env is None:
        raise RuntimeError(
            f"无法创建 {name}: {last_err}\n"
            "提示: LunarLander/BipedalWalker/CarRacing 需要 `pip install \"gymnasium[box2d]\"`，"
            "Hopper 需要 `pip install \"gymnasium[mujoco]\"`。"
        )
    if name == "carracing":
        env = CarRacingObs(env)
    return env


# --------------------------------------------------------------------------- #
# 向量化环境（同步，手动 autoreset）
# --------------------------------------------------------------------------- #
class VecEnv:
    """顺序执行 n 个环境；回合结束时自动 reset。

    step() 返回:
        obs            : (n, *obs_shape)  —— 已对结束的环境 reset 后的新观测
        reward         : (n,)
        terminated     : (n,) bool  真正的终止（摔倒/坠毁/成功）
        truncated      : (n,) bool  时间限制导致的截断
        final_obs      : {i: 回合最后一个真实观测}，用于截断时 bootstrap / SAC 的 next_obs
        episode_infos  : [(return, length), ...] 本步结束的回合统计（原始、未归一化的回报）
    """

    def __init__(self, env_fns, seed=0):
        self.envs = [fn() for fn in env_fns]
        self.n = len(self.envs)
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self.obs_dtype = np.uint8 if len(self.observation_space.shape) == 3 else np.float32
        self.seed = seed
        self._ret = np.zeros(self.n, dtype=np.float64)
        self._len = np.zeros(self.n, dtype=np.int64)
        for i, e in enumerate(self.envs):
            e.action_space.seed(seed + i)

    def reset(self):
        obs = [e.reset(seed=self.seed + i)[0] for i, e in enumerate(self.envs)]
        self._ret[:] = 0
        self._len[:] = 0
        return np.stack(obs).astype(self.obs_dtype)

    def step(self, actions):
        space = self.action_space
        obs_l, rew = [], np.zeros(self.n, dtype=np.float64)
        term = np.zeros(self.n, dtype=bool)
        trunc = np.zeros(self.n, dtype=bool)
        final_obs, ep_infos = {}, []
        for i, env in enumerate(self.envs):
            a = actions[i]
            if isinstance(space, gym.spaces.Box):
                a = np.clip(a, space.low, space.high)
            else:
                a = int(a)
            o, r, te, tr, _ = env.step(a)
            rew[i], term[i], trunc[i] = r, te, tr
            self._ret[i] += r
            self._len[i] += 1
            if te or tr:
                final_obs[i] = np.asarray(o, dtype=self.obs_dtype)
                ep_infos.append((float(self._ret[i]), int(self._len[i])))
                self._ret[i], self._len[i] = 0.0, 0
                o, _ = env.reset()
            obs_l.append(o)
        return np.stack(obs_l).astype(self.obs_dtype), rew, term, trunc, final_obs, ep_infos

    def close(self):
        for e in self.envs:
            e.close()


# --------------------------------------------------------------------------- #
# 归一化（等价于 SB3 的 VecNormalize）
# --------------------------------------------------------------------------- #
class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        m2 = self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot
        self.mean = self.mean + d * bc / tot
        self.var = m2 / tot
        self.count = tot


def make_normalize_fn(rms, clip=10.0, eps=1e-8):
    if rms is None:
        return lambda obs: obs
    return lambda obs: np.clip((obs - rms.mean) / np.sqrt(rms.var + eps), -clip, clip).astype(np.float32)


class VecNormalize:
    """观测标准化 + 回报缩放（按折扣回报的滑动标准差）。图像观测不做标准化。"""

    def __init__(self, venv, norm_obs=True, norm_reward=True, gamma=0.99, clip_obs=10.0, clip_reward=10.0, eps=1e-8):
        self.venv = venv
        self.n = venv.n
        self.observation_space, self.action_space = venv.observation_space, venv.action_space
        self.obs_dtype = venv.obs_dtype
        self.norm_reward, self.gamma, self.eps, self.clip_reward = norm_reward, gamma, eps, clip_reward
        self.obs_rms = RunningMeanStd(venv.observation_space.shape) if norm_obs else None
        self.ret_rms = RunningMeanStd(())
        self._disc_ret = np.zeros(venv.n)
        self.normalize_obs = make_normalize_fn(None)
        if norm_obs:
            self.normalize_obs = lambda obs: make_normalize_fn(self.obs_rms, clip_obs, eps)(obs)

    def reset(self):
        obs = self.venv.reset()
        if self.obs_rms is not None:
            self.obs_rms.update(obs)
        self._disc_ret[:] = 0
        return self.normalize_obs(obs)

    def step(self, actions):
        obs, rew, term, trunc, final, infos = self.venv.step(actions)
        if self.obs_rms is not None:
            self.obs_rms.update(obs)
        final = {i: self.normalize_obs(o[None])[0] for i, o in final.items()} if self.obs_rms is not None else final
        if self.norm_reward:
            self._disc_ret = self._disc_ret * self.gamma + rew
            self.ret_rms.update(self._disc_ret)
            self._disc_ret[term | trunc] = 0.0
            rew = np.clip(rew / np.sqrt(self.ret_rms.var + self.eps), -self.clip_reward, self.clip_reward)
        return self.normalize_obs(obs), rew, term, trunc, final, infos

    def close(self):
        self.venv.close()
