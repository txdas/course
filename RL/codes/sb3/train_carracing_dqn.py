import os
import multiprocessing as mp
import gymnasium as gym
from stable_baselines3 import DQN
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation, RecordVideo
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecFrameStack, VecTransposeImage,VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import constant_fn
import numpy as np


MODEL_DIR = "models"
LOG_DIR = "logs"
TENSORBOARD_DIR = "./tensorboard_logs/"
REPLAY_NAME = "dqn_replay_buffer.pkl"
SCORE_NAME = "best_score.txt"
LEARNING_STARTS = 15_000
RESUME_EPS = 0.05          # 续训时固定的探索率

# 文件名配置
LATEST_MODEL_NAME = "dqn_pong_latest.zip"
BEST_MODEL_NAME = "best_model.zip"  # 由 EvalCallback 自动生成


class RewardClip(gym.RewardWrapper):
    """固定裁剪,不依赖任何运行统计量,对 replay buffer 安全"""
    def __init__(self, env, low=-1.0, high=1.0):
        super().__init__(env)
        self.low, self.high = low, high

    def reward(self, r):
        return float(np.clip(r, self.low, self.high))

class ActionRepeat(gym.Wrapper):
    def __init__(self, env, repeat=4):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_r = 0.0
        for _ in range(self.repeat):
            obs, r, terminated, truncated, info = self.env.step(action)
            total_r += r
            if terminated or truncated:
                break
        return obs, total_r, terminated, truncated, info

def make_env(render_mode=None, video_folder=None):
    env = gym.make("CarRacing-v3", continuous=False, render_mode=render_mode)
    if video_folder is not None:
        env = RecordVideo(env, video_folder, episode_trigger=lambda ep: True)
    env = ActionRepeat(env, repeat=4)
    env = RewardClip(env)                    # 固定裁剪
    env = ResizeObservation(env, (84, 84))
    env = GrayscaleObservation(env, keep_dim=True)
    return env

def build_eval_env(render_mode=None, video_folder=None, seed=0):
    def _make():
        return Monitor(make_env(render_mode, video_folder))
    venv = DummyVecEnv([_make])
    venv.seed(seed)
    venv = VecFrameStack(venv, n_stack=4, channels_order="last")
    venv = VecTransposeImage(venv)
    return venv

def train_dqn(total_timesteps=500_000, continue_training=False, num_envs=4):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(TENSORBOARD_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, LATEST_MODEL_NAME)
    replay_path = os.path.join(MODEL_DIR, REPLAY_NAME)
    score_path = os.path.join(MODEL_DIR, SCORE_NAME)

    print(f"=== 创建 {num_envs} 个并行训练环境与预处理流水线 ===")
    env = make_vec_env(make_env, n_envs=num_envs, seed=0, vec_env_cls=SubprocVecEnv)
    env = VecFrameStack(env, n_stack=4, channels_order="last")
    env = VecTransposeImage(env)
    print(env.action_space)

    # ==================== 构建评估专用环境 ====================
    # 注意：EvalCallback 需要一个独立的评估环境（包装规则必须与训练环境完全一致）
    print("=== 创建评估专用环境 ===")
    eval_env = build_eval_env(seed=23)


    # 配置 EvalCallback 自动保存最优模型
    eval_freq_steps = max(10000 // num_envs, 1)
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=eval_freq_steps,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )

    if continue_training and os.path.exists(model_path):
        print(f"=== 从已有模型继续训练: {model_path} ===")
        model = DQN.load(
            model_path, env=env, device="mps",
            verbose=1, tensorboard_log=TENSORBOARD_DIR,
        )
        # 1) 恢复 replay buffer;没有就推迟训练起点,重新攒经验
        if os.path.exists(replay_path):
            model.load_replay_buffer(replay_path)   # 默认会截断末尾未完成的轨迹
            print(f"已恢复 replay buffer,当前 {model.replay_buffer.size()} 条")
        else:
            model.learning_starts = model.num_timesteps + LEARNING_STARTS
            print("未找到 replay buffer,将先重新收集经验再更新网络")
        # 2) 固定探索率,不再依赖线性调度
        model.exploration_schedule = constant_fn(RESUME_EPS)
        model.exploration_rate = RESUME_EPS
        if os.path.exists(score_path):
            with open(score_path) as f:
                eval_callback.best_mean_reward = float(f.read())
    else:
        print("=== 初始化并开始全新训练 DQN (CnnPolicy) 模型 ===")
        model = DQN(
            "CnnPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=50_000,          # 控制内存占用，避免图像 Replay Buffer 撑爆内存
            optimize_memory_usage=True,
            replay_buffer_kwargs=dict(handle_timeout_termination=False),
            learning_starts=15_000,       # 预存足够多的探索经验后再启动网络更新
            batch_size=64,
            tau=1.0,                     # 目标网络采用硬更新
            target_update_interval=5000,  # 每 5000 步同步更新一次 Target Network
            train_freq=4,                # 每 4 步训练一次
            gradient_steps=num_envs,
            exploration_fraction=0.2,    # 延长 epsilon 衰减占比，保证前期充分探索
            exploration_final_eps=0.05,  # 最终保留 5% 的随机探索概率
            gamma=0.99,
            device="mps",
            verbose=1,
            tensorboard_log=TENSORBOARD_DIR
        )

    model.learn(
        total_timesteps=total_timesteps,
        log_interval=2,
        reset_num_timesteps=not continue_training,
        callback=eval_callback
    )

    model.save(model_path)
    model.save_replay_buffer(replay_path)
    with open(score_path, "w") as f:
        f.write(str(eval_callback.best_mean_reward))
    print(f"模型已保存: {model_path}")
    env.close()
    eval_env.close()

def evaluate_dqn(num_episodes=3, use_best_model=True):
    """加载模型并启动可视化回放测试"""
    model_name = BEST_MODEL_NAME if use_best_model else LATEST_MODEL_NAME
    model_path = os.path.join(MODEL_DIR, model_name)

    if not os.path.exists(model_path):
        print(f"错误: 未找到模型文件 {model_path}，请先运行训练！")
        return

    print(f"=== 加载模型 [{model_name}] 并启动可视化回放 ===")
    eval_env = build_eval_env(render_mode="human" ,seed=43)
    loaded_model = DQN.load(model_path, env=eval_env,device="cpu")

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
    # macOS/Linux 多进程上下文重置，防止渲染与 PyTorch 冲突崩溃
    mp.set_start_method("spawn", force=True)

    # 启动训练（建议 50万步可达到较好效果）
    train_dqn(total_timesteps=500_000, continue_training=False, num_envs=8)

    # 训练结束后进行可视化回放评估
    evaluate_dqn(num_episodes=3, use_best_model=True)
