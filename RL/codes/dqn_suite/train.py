#!/usr/bin/env python3
"""通用 DQN 训练入口。

    python train.py --env cartpole
    python train.py --env pong          --double --dueling --per
    python train.py --env carracing                                  # 预设已开启 Double + Dueling
    python train.py --env bipedalwalker --per --lr 1e-4
    python train.py --resume runs/carracing/<run_name> --total-steps 2000000   # 断点续训

术语:total_steps / target_update / eps_decay_steps 都以"环境 step 总数(所有并行环境合计)"计;
train_freq 以"向量化 step 次数"计(1 次向量化 step = num_envs 个环境 step)。
"""
import dataclasses
import json
import os
import time
from collections import deque

import numpy as np

from dqn import (DQNAgent, LinearSchedule, ReplayBuffer, build_env, evaluate,
                 get_device, load_config, make_vec_env, set_seed)
from dqn.utils import CSVLogger


def make_reward_fn(cfg):
    """训练用奖励变换(日志里的回报始终是原始奖励)。"""
    def fn(r):
        if cfg.reward_mode == "sign":
            r = np.sign(r)
        r = r * cfg.reward_scale
        if cfg.reward_clip is not None:
            r = np.clip(r, -cfg.reward_clip, cfg.reward_clip)
        return r.astype(np.float32)
    return fn


def run_name_of(cfg):
    tags = ["dqn"] + [n for n in ("double", "dueling", "per", "noisy") if getattr(cfg, n)]
    return cfg.run_name or "_".join(tags) + f"_s{cfg.seed}"


def main(argv=None):
    cfg, resume = load_config(argv)
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    run_dir = resume or os.path.join(cfg.out_dir, cfg.env, run_name_of(cfg))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fp:
        json.dump(dataclasses.asdict(cfg), fp, ensure_ascii=False, indent=2)
    print(f"[run] {run_dir} | device={device} | env={cfg.env_id} | num_envs={cfg.num_envs}")

    envs = make_vec_env(cfg, cfg.seed)
    eval_env = build_env(cfg, cfg.seed + 10_000)
    obs_space, act_space = envs.observation_space, envs.action_space
    print(f"[env] obs {obs_space.shape} {obs_space.dtype} | actions {act_space.n}")

    agent = DQNAgent(cfg, obs_space.shape, act_space.n, device)
    buf = ReplayBuffer(cfg.buffer_size, cfg.num_envs, obs_space.shape, obs_space.dtype,
                       prioritized=cfg.per, alpha=cfg.per_alpha)
    print(f"[buffer] {len(buf.obs):,} 行 x {cfg.num_envs} 环境 | 约 {buf.memory_mb:,.0f} MB")

    timesteps, best_eval = 0, -float("inf")
    if resume:
        ckpt_path = os.path.join(resume, "last.pt")
        import torch
        ckpt = torch.load(ckpt_path, map_location=device)
        agent.load_state(ckpt)
        timesteps = int(ckpt["meta"].get("timesteps", 0))
        best_eval = float(ckpt["meta"].get("best_eval", best_eval))
        print(f"[resume] 从 {ckpt_path} 恢复,timesteps={timesteps:,};回放缓冲区不会恢复,将重新填充")

    eps_fn = LinearSchedule(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)
    reward_fn = make_reward_fn(cfg)
    ep_log = CSVLogger(os.path.join(run_dir, "train_episodes.csv"), ["timesteps", "return", "length"])
    eval_log = CSVLogger(os.path.join(run_dir, "eval.csv"), ["timesteps", "mean_return", "std_return"])

    obs = envs.reset(seed=cfg.seed + timesteps)
    recent = deque(maxlen=20)
    n_episodes, vec_steps = 0, 0
    loss_v = q_v = float("nan")
    next_sync = timesteps + cfg.target_update
    next_eval = (timesteps // cfg.eval_every + 1) * cfg.eval_every
    next_save = (timesteps // cfg.save_every + 1) * cfg.save_every
    next_log = (timesteps // cfg.log_every + 1) * cfg.log_every
    start_ts, t0 = timesteps, time.time()

    def save_last():
        agent.save(os.path.join(run_dir, "last.pt"), timesteps=timesteps, best_eval=best_eval)

    try:
        while timesteps < cfg.total_steps:
            eps = 0.0 if cfg.noisy else eps_fn(timesteps)          # Noisy Nets 不需要 ε-贪婪
            actions = agent.act(obs, eps)
            next_obs, rew, term, trunc, infos = envs.step(actions)
            buf.add(obs, actions, reward_fn(rew), term, trunc)
            obs = next_obs
            timesteps += cfg.num_envs
            vec_steps += 1

            for info in infos:
                if "episode" in info:
                    n_episodes += 1
                    recent.append(info["episode"]["r"])
                    ep_log.log(timesteps, info["episode"]["r"], info["episode"]["l"])

            # ---- 学习 ----
            if len(buf) >= max(cfg.learning_starts, cfg.batch_size) and vec_steps % cfg.train_freq == 0:
                beta = min(1.0, cfg.per_beta0 + (1 - cfg.per_beta0) * timesteps / cfg.total_steps)
                for _ in range(cfg.gradient_steps):
                    batch = buf.sample(cfg.batch_size, beta)
                    stats = agent.learn(batch)
                    if cfg.per:
                        buf.update_priorities(batch["idx"], stats["td"])
                    loss_v, q_v = stats["loss"], stats["q_mean"]

            # ---- 同步目标网络 ----
            if timesteps >= next_sync:
                agent.sync_target()
                next_sync += cfg.target_update

            # ---- 日志 ----
            if timesteps >= next_log:
                sps = (timesteps - start_ts) / (time.time() - t0)
                avg = np.mean(recent) if recent else float("nan")
                print(f"steps {timesteps:>9,} | episodes {n_episodes:>5} | avg20 {avg:9.2f} | "
                      f"eps {eps:.3f} | loss {loss_v:.4f} | Q {q_v:8.3f} | {sps:6.0f} sps")
                next_log += cfg.log_every

            # ---- 评估 + 保存最优 ----
            if timesteps >= next_eval:
                rets, _ = evaluate(agent, eval_env, cfg.eval_episodes, cfg.eval_eps)
                mean, std = float(np.mean(rets)), float(np.std(rets))
                eval_log.log(timesteps, mean, std)
                tag = ""
                if mean > best_eval:
                    best_eval = mean
                    agent.save(os.path.join(run_dir, "best.pt"), timesteps=timesteps, best_eval=best_eval)
                    tag = "  (new best)"
                print(f"==== [eval] steps {timesteps:,}: {mean:.2f} ± {std:.2f}{tag} ====")
                next_eval += cfg.eval_every

            # ---- 定期保存(用于续训) ----
            if timesteps >= next_save:
                save_last()
                next_save += cfg.save_every
    except KeyboardInterrupt:
        print("\n[interrupt] 收到 Ctrl-C,保存当前进度后退出")
    finally:
        save_last()
        ep_log.close()
        eval_log.close()
        envs.close()
        eval_env.close()
    print(f"[done] timesteps={timesteps:,} | best_eval={best_eval:.2f} | 输出目录:{run_dir}")


if __name__ == "__main__":          # SubprocVecEnv 使用 spawn,必须有此保护
    main()
