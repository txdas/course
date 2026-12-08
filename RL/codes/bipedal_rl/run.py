"""
run.py —— 统一入口

  python run.py --algo sac                     # 训练后自动可视化回放
  python run.py --algo ppo --steps 2000000     # 指定训练步数
  python run.py --algo td3 --resume            # 断点续训（再训练 --steps 步）
  python run.py --algo a2c --play              # 只回放（默认用 best.pt，加 --last 用最终模型）
  python run.py --algo ddpg --no-render        # 只训练，不回放
"""
import argparse
import importlib
import multiprocessing as mp

from rl_common import play

ALGOS = ["ppo", "a2c", "ddpg", "td3", "sac"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--steps", type=int, help="本次运行训练的环境步数")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", help="auto / cpu / cuda / mps")
    p.add_argument("--resume", action="store_true", help="从 last.pt 断点续训")
    p.add_argument("--play", action="store_true", help="只回放，不训练")
    p.add_argument("--last", action="store_true", help="回放最终模型而不是最佳模型")
    p.add_argument("--episodes", type=int, default=3, help="回放回合数")
    p.add_argument("--no-render", action="store_true", help="训练结束后不回放")
    args = p.parse_args()

    mod = importlib.import_module(args.algo)
    cfg = mod.Config()
    for name, value in [("total_timesteps", args.steps), ("num_envs", args.num_envs),
                        ("seed", args.seed), ("device", args.device)]:
        if value is not None:
            setattr(cfg, name, value)

    if not args.play:
        mod.train(cfg, continue_training=args.resume)
    if args.play or not args.no_render:
        play(mod.ALGO, mod.build_act_fn, cfg, args.episodes, use_best=not args.last)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)   # 多进程安全启动方式（macOS / Linux）
    main()
