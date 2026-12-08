#!/usr/bin/env python3
"""评估 / 回放已训练的智能体。配置、网络结构、观测形状都从 checkpoint 里读取,无需重复指定开关。

    python evaluate.py --run runs/carracing/dqn_double_dueling_s0                 # 默认用 best.pt
    python evaluate.py --run runs/carracing/dqn_double_dueling_s0 --ckpt last --episodes 10
    python evaluate.py --run runs/bipedalwalker/<run> --render                    # 弹出窗口观看
    python evaluate.py --run runs/pong/<run> --video-dir videos                   # 录制 mp4(需要 moviepy)
    python evaluate.py --ckpt-path some/where/best.pt --episodes 5
"""
import argparse
import os

import gymnasium as gym
import numpy as np

from dqn import DQNAgent, build_env, evaluate, get_device


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="训练输出目录")
    p.add_argument("--ckpt", default="best", choices=["best", "last"], help="使用 run 目录下的哪个权重")
    p.add_argument("--ckpt-path", default=None, help="直接指定权重文件(优先于 --run)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--eps", type=float, default=None, help="评估时的 ε;默认使用训练配置中的 eval_eps")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="auto")
    p.add_argument("--render", action="store_true", help="human 模式实时渲染")
    p.add_argument("--video-dir", default=None, help="录制视频到该目录")
    args = p.parse_args(argv)
    if not args.ckpt_path and not args.run:
        p.error("需要 --run 或 --ckpt-path")
    return args


def main(argv=None):
    args = parse_args(argv)
    path = args.ckpt_path or os.path.join(args.run, f"{args.ckpt}.pt")
    agent, ckpt = DQNAgent.from_checkpoint(path, get_device(args.device))
    cfg = agent.cfg
    eps = cfg.eval_eps if args.eps is None else args.eps
    print(f"[load] {path} | env={cfg.env_id} | 训练步数={ckpt['meta'].get('timesteps')} | eval ε={eps}")

    render_mode = "human" if args.render else ("rgb_array" if args.video_dir else None)
    env = build_env(cfg, args.seed, render_mode=render_mode)
    if args.video_dir:
        env = gym.wrappers.RecordVideo(env, args.video_dir, episode_trigger=lambda i: True)

    returns, lengths = evaluate(agent, env, args.episodes, eps, seed=args.seed)
    for i, (r, l) in enumerate(zip(returns, lengths), 1):
        print(f"  episode {i}: return {r:8.2f} | length {l}")
    print(f"[result] mean {np.mean(returns):.2f} ± {np.std(returns):.2f} over {len(returns)} episodes")
    env.close()


if __name__ == "__main__":
    main()
