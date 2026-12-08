"""配置:一个 dataclass + 每个环境一组预设 + 自动生成的命令行。

用法:
    python train.py --env carracing                       # 使用预设
    python train.py --env carracing --lr 5e-5 --per       # 在预设上覆盖
    python train.py --resume runs/carracing/<run_name>    # 断点续训
"""
import argparse
import json
import os
import typing
from dataclasses import dataclass, field, fields, replace
from typing import Optional


@dataclass
class DQNConfig:
    # ---------------- 环境 ----------------
    env: str = "cartpole"               # 预设名(PRESETS 的键)
    env_id: str = "CartPole-v1"         # gymnasium 环境 id
    env_kind: str = "vector"            # atari | carracing | box2d_continuous | vector
    env_kwargs: dict = field(default_factory=dict)   # 透传给 gym.make,如 {"hardcore": true}
    num_envs: int = 1                   # 并行环境数
    vec_env: str = "auto"               # auto | dummy | subproc
    action_repeat: int = 1              # 动作重复(CarRacing / Bipedal 使用;Atari 固定为 4)
    frame_stack: int = 4                # 帧堆叠(仅图像环境)
    discretize_bins: int = 3            # 连续动作离散化:每维取 bins 个值,总动作数 bins**dim
    reward_mode: str = "none"           # none | sign(裁剪为 -1/0/+1)
    reward_scale: float = 1.0           # 训练用奖励 = 原始奖励 * scale
    reward_clip: Optional[float] = None  # 缩放后再裁剪到 [-clip, clip]

    # ---------------- 算法 ----------------
    double: bool = False                # Double DQN
    dueling: bool = False               # Dueling 结构
    per: bool = False                   # 优先经验回放
    noisy: bool = False                 # Noisy Nets(开启后不再使用 ε-贪婪)
    gamma: float = 0.99
    lr: float = 1e-4
    adam_eps: float = 1.5e-4
    batch_size: int = 32
    grad_clip: float = 10.0
    hidden_dim: int = 256               # 图像:全连接头宽度(512);向量:编码器/头宽度
    buffer_size: int = 100_000          # 总 transition 数(所有并行环境合计)
    learning_starts: int = 10_000       # 缓冲区至少有这么多 transition 才开始训练
    train_freq: int = 4                 # 每多少次"向量化 step"做一次训练
    gradient_steps: int = 1             # 每次训练做多少次梯度更新
    target_update: int = 1000           # 每多少个环境 step 同步一次目标网络
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 100_000      # ε 线性衰减所用的环境 step 数
    per_alpha: float = 0.6
    per_beta0: float = 0.4

    # ---------------- 训练 / 评估 / 日志 ----------------
    total_steps: int = 1_000_000        # 总环境 step 数(所有并行环境合计)
    eval_every: int = 50_000
    eval_episodes: int = 5
    eval_eps: float = 0.0               # 评估时的 ε(Atari 常用 0.05)
    save_every: int = 50_000            # 保存 last.pt(用于续训)的间隔
    log_every: int = 10_000
    seed: int = 0
    device: str = "auto"                # auto | cpu | cuda | mps
    out_dir: str = "runs"
    run_name: Optional[str] = None


# ----------------------------------------------------------------------------
# 预设:每个环境一组"合理起点"超参数(需要根据你的机器和目标继续调)
# ----------------------------------------------------------------------------
PRESETS = {
    # 冒烟测试 / 教学用:几分钟内能学会
    "cartpole": dict(
        env_id="CartPole-v1", env_kind="vector", num_envs=1,
        hidden_dim=128, lr=1e-3, batch_size=64, buffer_size=50_000,
        learning_starts=1_000, train_freq=1, gradient_steps=1, target_update=500,
        eps_decay_steps=20_000, eps_end=0.05, double=True,
        total_steps=100_000, eval_every=10_000, eval_episodes=5, eval_eps=0.0,
        save_every=20_000, log_every=5_000,
    ),
    # Atari 经典基准
    "pong": dict(
        env_id="ALE/Pong-v5", env_kind="atari", num_envs=1, frame_stack=4,
        reward_mode="sign", hidden_dim=512, lr=1e-4, adam_eps=1.5e-4, batch_size=32,
        buffer_size=100_000, learning_starts=20_000, train_freq=4, gradient_steps=1,
        target_update=1000, eps_decay_steps=100_000, eps_end=0.01,
        total_steps=1_000_000, eval_every=50_000, eval_episodes=5, eval_eps=0.05,
    ),
    # CarRacing-v3,离散动作版(continuous=False,5 个动作)
    "carracing": dict(
        env_id="CarRacing-v3", env_kind="carracing", num_envs=4,
        action_repeat=4, frame_stack=4, reward_mode="none",
        hidden_dim=512, lr=1e-4, adam_eps=1.5e-4, batch_size=64,
        buffer_size=100_000, learning_starts=10_000, train_freq=1, gradient_steps=1,
        target_update=1000, eps_decay_steps=200_000, eps_end=0.05,
        double=True, dueling=True,
        total_steps=1_000_000, eval_every=25_000, eval_episodes=3, eval_eps=0.0,
    ),
    # BipedalWalker-v3:连续动作 -> 把每个关节离散成 {-1,0,+1},共 3^4=81 个动作
    "bipedalwalker": dict(
        env_id="BipedalWalker-v3", env_kind="box2d_continuous", num_envs=8,
        action_repeat=2, discretize_bins=3, reward_scale=0.1,
        hidden_dim=256, lr=3e-4, batch_size=128, buffer_size=300_000,
        learning_starts=10_000, train_freq=1, gradient_steps=2, target_update=2000,
        eps_decay_steps=300_000, eps_end=0.05, double=True, dueling=True,
        total_steps=3_000_000, eval_every=50_000, eval_episodes=5, eval_eps=0.0,
    ),
}


def get_preset(name: str) -> DQNConfig:
    if name not in PRESETS:
        raise KeyError(f"未知环境预设 {name!r},可选:{list(PRESETS)}")
    return DQNConfig(**{**PRESETS[name], "env": name})


# ----------------------------------------------------------------------------
# 命令行:由 dataclass 字段自动生成,默认值为 None 表示"未指定,使用预设"
# ----------------------------------------------------------------------------
def _base_type(tp):
    if typing.get_origin(tp) is typing.Union:                  # Optional[X] -> X
        tp = [a for a in typing.get_args(tp) if a is not type(None)][0]
    return tp


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DQN 家族(DQN/Double/Dueling/PER/Noisy)通用训练脚本")
    hints = typing.get_type_hints(DQNConfig)
    for f in fields(DQNConfig):
        flag = "--" + f.name.replace("_", "-")
        tp = _base_type(hints[f.name])
        if f.name == "env":
            p.add_argument(flag, choices=list(PRESETS), default=None, help="环境预设")
        elif tp is bool:
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif tp is dict:
            p.add_argument(flag, type=json.loads, default=None, help='JSON 字符串,如 \'{"hardcore": true}\'')
        else:
            p.add_argument(flag, type=tp, default=None)
    p.add_argument("--resume", default=None, help="续训:填写已有的运行目录(其中需含 config.json 和 last.pt)")
    return p


def load_config(argv=None):
    """返回 (cfg, resume_dir)。优先级:命令行 > (续训时的 config.json | 预设) > 默认值"""
    args = build_parser().parse_args(argv)
    overrides = {f.name: getattr(args, f.name) for f in fields(DQNConfig)
                 if getattr(args, f.name) is not None}
    if args.resume:
        with open(os.path.join(args.resume, "config.json"), encoding="utf-8") as fp:
            base = DQNConfig(**json.load(fp))
    else:
        base = get_preset(overrides.get("env", "cartpole"))
    return replace(base, **overrides), args.resume
