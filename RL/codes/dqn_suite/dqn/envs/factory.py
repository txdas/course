"""按 cfg.env_kind 组装环境;新增一个环境只需要在 build_env 里加一个分支。"""
from functools import partial

import gymnasium as gym

from .vec_env import DummyVecEnv, SubprocVecEnv
from .wrappers import ActionRepeat, DiscretizeAction, FrameStack, GrayCrop


def build_env(cfg, seed: int = 0, render_mode=None):
    """构造单个环境(顶层函数,可被 pickle,供子进程使用)。"""
    kwargs = dict(cfg.env_kwargs)
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    kind = cfg.env_kind

    if kind == "atari":
        import ale_py                                    # noqa: F401  (注册 ALE 环境)
        if hasattr(gym, "register_envs"):
            gym.register_envs(ale_py)
        # frameskip=1 + repeat_action_probability=0:跳帧交给 AtariPreprocessing,
        # 并关闭 v5 默认 25% 的"粘滞动作",与原始 DQN 设定一致
        env = gym.make(cfg.env_id, frameskip=1, repeat_action_probability=0.0, **kwargs)
        env = gym.wrappers.AtariPreprocessing(
            env, noop_max=30, frame_skip=4, screen_size=84,
            grayscale_obs=True, terminal_on_life_loss=False)     # 需要 opencv-python
        env = FrameStack(env, cfg.frame_stack)

    elif kind == "carracing":
        # continuous=False -> Discrete(5):0 无操作 / 1 左转 / 2 右转 / 3 油门 / 4 刹车
        env = gym.make(cfg.env_id, continuous=False, **kwargs)
        env = ActionRepeat(env, cfg.action_repeat)
        env = GrayCrop(env)                                       # 96x96x3 -> 84x84 灰度
        env = FrameStack(env, cfg.frame_stack)

    elif kind == "box2d_continuous":                              # BipedalWalker 等连续动作环境
        env = gym.make(cfg.env_id, **kwargs)
        env = DiscretizeAction(env, cfg.discretize_bins)
        if cfg.action_repeat > 1:
            env = ActionRepeat(env, cfg.action_repeat)

    elif kind == "vector":                                        # CartPole 等低维离散动作环境
        env = gym.make(cfg.env_id, **kwargs)
        if cfg.action_repeat > 1:
            env = ActionRepeat(env, cfg.action_repeat)

    else:
        raise ValueError(f"未知 env_kind: {kind!r}")

    env.action_space.seed(seed)
    return env


def make_vec_env(cfg, seed: int):
    fns = [partial(build_env, cfg, seed + i) for i in range(cfg.num_envs)]
    mode = cfg.vec_env
    if mode == "auto":
        mode = "subproc" if cfg.num_envs > 1 else "dummy"
    return SubprocVecEnv(fns) if mode == "subproc" else DummyVecEnv(fns)
