"""每个 (算法, 环境) 的默认超参数。优先级: 算法默认 < 环境覆盖 < 命令行 --set key=value。

说明
- total_steps 以"智能体决策步数"计（CarRacing 已含 action_repeat=2，即一步对应 2 帧）。
- on-policy 的 log_interval 单位是 rollout 轮数；SAC/TD3 的 log_interval 单位是环境步数。
- 这些是比较合理的起点，不是精调结果；不同种子之间方差很大，建议多跑几个 seed。
"""

ALGO_DEFAULTS = {
    "ppo": dict(
        n_envs=8, n_steps=256, epochs=10, minibatch_size=256, lr=3e-4, lr_decay=True,
        gamma=0.99, gae_lambda=0.95, clip=0.2, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5,
        norm_adv=True, target_kl=None, hidden=64, init_log_std=0.0,
        normalize=True, norm_reward=True,
        total_steps=1_000_000, eval_freq=50_000, eval_episodes=5, log_interval=5,
    ),
    "a2c": dict(
        n_envs=16, n_steps=16, lr=7e-4, lr_decay=True,
        gamma=0.99, gae_lambda=0.95, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5,
        norm_adv=False, hidden=64, init_log_std=0.0,
        normalize=True, norm_reward=True,
        total_steps=2_000_000, eval_freq=50_000, eval_episodes=5, log_interval=50,
    ),
    "sac": dict(
        n_envs=1, lr=3e-4, gamma=0.99, tau=0.005, batch_size=256, buffer_size=1_000_000,
        learning_starts=10_000, utd=1, hidden=256, feat_dim=256, init_alpha=1.0,
        normalize=False, norm_reward=False,
        total_steps=500_000, eval_freq=20_000, eval_episodes=5, log_interval=5_000,
    ),
    # TD3: 确定性策略 + 探索噪声 + 目标策略平滑 + 双 Q 取小 + 延迟策略更新
    "td3": dict(
        n_envs=1, lr=3e-4, gamma=0.99, tau=0.005, batch_size=256, buffer_size=1_000_000,
        learning_starts=10_000, utd=1, hidden=256, feat_dim=256,
        expl_noise=0.1, policy_noise=0.2, noise_clip=0.5, policy_delay=2,
        normalize=False, norm_reward=False,
        total_steps=500_000, eval_freq=20_000, eval_episodes=5, log_interval=5_000,
    ),
}

ENV_OVERRIDES = {
    "ppo": {
        "lunarlander": dict(n_steps=128, epochs=4, ent_coef=0.01, normalize=False, norm_reward=False,
                            total_steps=1_000_000),
        "bipedalwalker": dict(n_envs=16, n_steps=512, minibatch_size=512, total_steps=3_000_000),
        "hopper": dict(total_steps=1_000_000),
        "carracing": dict(n_steps=256, epochs=4, lr=2.5e-4, ent_coef=0.01, total_steps=2_000_000,
                          eval_freq=100_000, eval_episodes=3, log_interval=2),
    },
    "a2c": {
        "lunarlander": dict(ent_coef=0.01, normalize=False, norm_reward=False, total_steps=1_000_000),
        "bipedalwalker": dict(n_steps=32, lr=3e-4, total_steps=3_000_000),
        "hopper": dict(n_steps=32, total_steps=2_000_000),
        "carracing": dict(n_envs=8, n_steps=32, lr=2.5e-4, ent_coef=0.01, total_steps=2_000_000,
                          eval_freq=100_000, eval_episodes=3, log_interval=20),
    },
    "sac": {
        "lunarlander": dict(learning_starts=5_000, total_steps=300_000),
        "bipedalwalker": dict(total_steps=500_000),
        "hopper": dict(total_steps=300_000),
        # 图像 SAC：缓冲区按内存折中 (每条 transition 约 64KB，3 万条约 2GB)
        "carracing": dict(buffer_size=30_000, batch_size=128, learning_starts=5_000, init_alpha=0.1,
                          total_steps=300_000, eval_freq=30_000, eval_episodes=3),
    },
    "td3": {
        "lunarlander": dict(learning_starts=5_000, total_steps=300_000),
        "bipedalwalker": dict(total_steps=500_000),
        "hopper": dict(total_steps=300_000),
        "carracing": dict(buffer_size=30_000, batch_size=128, learning_starts=5_000,
                          total_steps=300_000, eval_freq=30_000, eval_episodes=3),
    },
}


def get_config(algo, env):
    cfg = dict(ALGO_DEFAULTS[algo])
    cfg.update(ENV_OVERRIDES[algo].get(env, {}))
    return cfg
