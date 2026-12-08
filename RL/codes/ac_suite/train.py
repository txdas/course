"""统一入口。

训练:
    python train.py --algo ppo --env hopper
    python train.py --algo sac --env bipedalwalker --seed 1
    python train.py --algo td3 --env hopper
    python train.py --algo a2c --env lunarlander --set n_envs=8 lr=5e-4

评估 / 可视化已训练好的模型:
    python train.py --algo ppo --env hopper --eval-only --checkpoint runs/hopper_ppo_s0/best.pt --render
"""
import argparse
import ast
import os
import time
from types import SimpleNamespace

import torch

from a2c import A2C
from configs import get_config
from envs import ENV_IDS, RunningMeanStd, VecEnv, VecNormalize, is_image_env, make_env, make_normalize_fn, resolve_continuous
from ppo import PPO
from sac import SAC
from td3 import TD3
from utils import Logger, evaluate, get_device, set_seed

ALGOS = {"a2c": A2C, "ppo": PPO, "sac": SAC, "td3": TD3}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=ALGOS)
    p.add_argument("--env", required=True, choices=ENV_IDS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto / cpu / cuda / mps")
    p.add_argument("--action-type", default="auto", choices=["auto", "discrete", "continuous"],
                   help="仅对 LunarLander / CarRacing 有意义")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--log-root", default="runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆盖任意超参数，如 lr=1e-4 n_steps=128")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--render", action="store_true")
    p.add_argument("--episodes", type=int, default=5, help="eval-only 时的评估回合数")
    return p.parse_args()


def build_cfg(args):
    cfg = get_config(args.algo, args.env)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise KeyError(f"未知超参数 {k}，可选: {sorted(cfg)}")
        cfg[k] = ast.literal_eval(v)
    if args.total_steps is not None:
        cfg["total_steps"] = args.total_steps
    return SimpleNamespace(**cfg)


def main():
    args = parse_args()
    cfg = build_cfg(args)
    set_seed(args.seed)
    device = get_device(args.device)
    continuous = resolve_continuous(args.env, args.action_type, args.algo)
    image = is_image_env(args.env)
    env_fn = lambda render_mode=None: make_env(args.env, continuous, render_mode)

    # ----------------------------------------------------------------- 评估
    if args.eval_only:
        assert args.checkpoint, "--eval-only 需要 --checkpoint"
        env = env_fn("human" if args.render else None)
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if "cfg" in ck.get("meta", {}):   # 用训练时的超参数重建网络（如 hidden 大小）
            cfg = SimpleNamespace(**ck["meta"]["cfg"])
        agent = ALGOS[args.algo](env.observation_space, env.action_space, cfg, device)
        agent.load_state(ck["agent"])
        rms = None
        if "obs_rms" in ck:
            rms = RunningMeanStd(env.observation_space.shape)
            rms.mean, rms.var = ck["obs_rms"]["mean"], ck["obs_rms"]["var"]
        mean, std = evaluate(agent, env, make_normalize_fn(rms) if rms else None, args.episodes)
        print(f"eval over {args.episodes} episodes: {mean:.1f} ± {std:.1f}")
        return

    # ----------------------------------------------------------------- 训练
    run_name = f"{args.env}_{args.algo}_s{args.seed}"
    logger = Logger(os.path.join(args.log_root, run_name))
    print(f"run={run_name}  device={device}  continuous={continuous}  cfg={vars(cfg)}")

    venv = VecEnv([env_fn for _ in range(cfg.n_envs)], seed=args.seed)
    if cfg.normalize or cfg.norm_reward:
        venv = VecNormalize(venv, norm_obs=cfg.normalize and not image, norm_reward=cfg.norm_reward, gamma=cfg.gamma)
    eval_env = env_fn()

    agent = ALGOS[args.algo](venv.observation_space, venv.action_space, cfg, device)
    agent.meta = {"algo": args.algo, "env": args.env, "continuous": continuous, "seed": args.seed, "cfg": vars(cfg)}
    t0 = time.time()
    agent.learn(venv, eval_env, logger, cfg.total_steps)
    agent.save(os.path.join(logger.dir, "final.pt"))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {logger.dir}")
    logger.close()
    venv.close()


if __name__ == "__main__":
    main()
