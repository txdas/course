import os
import multiprocessing as mp
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

def make_env(render_mode=None):
    """
    创建并包装 BipedalWalker-v3 环境
    """
    env = gym.make("BipedalWalker-v3", render_mode=render_mode)
    env = Monitor(env)
    return env

def linear_schedule(initial_value: float):
    """
    线性学习率衰减函数，提升后期收敛平稳性
    """
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func

def train_bipedal_walker(total_timesteps=1_000_000, num_envs=4, continue_training=False):
    """
    使用 PPO 算法训练 BipedalWalker-v3（支持断点续训与归一化状态加载）
    """
    model_dir = "models"
    log_dir = "logs"
    tensorboard_dir = "./tensorboard_logs/"

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "ppo_bipedal_walker.zip")
    vec_normalize_path = os.path.join(model_dir, "vec_normalize.pkl")

    print(f"=== 创建 {num_envs} 个并行训练环境与预处理流水线 ===")
    env = SubprocVecEnv([lambda: make_env(render_mode=None) for _ in range(num_envs)])

    # 初始化或加载训练环境的 VecNormalize
    if continue_training and os.path.exists(vec_normalize_path):
        print(f"=== 加载已保存的归一化统计量状态: {vec_normalize_path} ===")
        env = VecNormalize.load(vec_normalize_path, env)
        env.training = True  # 训练时保持更新状态
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    print("=== 创建评估专用环境 ===")
    eval_env = DummyVecEnv([lambda: make_env(render_mode=None)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    # 强制共享训练环境的观测值滑动均值与方差 (obs_rms)
    eval_env.obs_rms = env.obs_rms

    # 配置 EvalCallback（每隔一定步数评估一次并保存最佳模型）
    eval_freq_steps = max(10000 // num_envs, 1)
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=eval_freq_steps,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )

    if continue_training and os.path.exists(model_path):
        print(f"=== 从已有模型继续训练: {model_path} ===")
        model = PPO.load(
            model_path,
            env=env,
            verbose=1,
            device="auto",
            tensorboard_log=tensorboard_dir
        )
    else:
        print("=== 初始化并开始全新训练 PPO (MlpPolicy) 模型 ===")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=linear_schedule(3e-4),
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            max_grad_norm=0.5,
            policy_kwargs=dict(ortho_init=True),
            device="auto",
            tensorboard_log=tensorboard_dir
        )

    # 执行训练（若为断点续训，可选择 reset_num_timesteps=False 延续历史步数计数）
    model.learn(
        total_timesteps=total_timesteps,
        log_interval=10,
        reset_num_timesteps=not continue_training,
        callback=eval_callback
    )

    # 保存最终模型与归一化状态
    model.save(model_path)
    env.save(vec_normalize_path)
    print(f"模型与归一化状态已成功保存至: {model_dir}")

    env.close()
    eval_env.close()

def evaluate_bipedal_walker(num_episodes=3, use_best_model=True):
    """
    加载最优/最新模型及对应的归一化状态，启动可视化回放测试
    """
    model_dir = "models"
    model_name = "best_model.zip" if use_best_model else "ppo_bipedal_walker.zip"
    model_path = os.path.join(model_dir, model_name)
    vec_normalize_path = os.path.join(model_dir, "vec_normalize.pkl")

    if not os.path.exists(model_path):
        print(f"错误: 未找到模型文件 {model_path}，请先运行训练！")
        return

    print(f"=== 加载模型 [{model_name}] 并启动可视化回放 ===")
    eval_env = DummyVecEnv([lambda: make_env(render_mode="human")])

    # 测试环境加载训练时保存的 VecNormalize 状态，并关闭训练更新
    if os.path.exists(vec_normalize_path):
        eval_env = VecNormalize.load(vec_normalize_path, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False # 测试时无需归一化奖励

    loaded_model = PPO.load(model_path, env=eval_env)

    for episode in range(num_episodes):
        obs = eval_env.reset()
        episode_reward = 0.0
        done = False

        while not done:
            action, _states = loaded_model.predict(obs, deterministic=True)
            obs, reward, done_arr, info = eval_env.step(action)
            episode_reward += reward[0]
            done = done_arr[0]

        print(f"第 {episode + 1} 回合结束，本局总得分: {episode_reward:.2f}")

    eval_env.close()
    print("测试回放结束！")

if __name__ == "__main__":
    # 多进程安全启动方式（适用于 macOS 和 Linux）
    mp.set_start_method("spawn", force=True)

    # 1. 训练阶段（若需断点续训，可将 continue_training 设为 True）
    train_bipedal_walker(total_timesteps=1_000_000, num_envs=4, continue_training=False)

    # 2. 可视化测试阶段
    evaluate_bipedal_walker(num_episodes=3, use_best_model=True)
