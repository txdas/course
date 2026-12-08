import os
import gymnasium as gym
from stable_baselines3 import PPO
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation, RecordVideo
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecFrameStack, VecTransposeImage,VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env


MODEL_DIR = "models"
LOG_DIR = "logs"
TENSORBOARD_DIR = "./tensorboard_logs/"

# 文件名配置
LATEST_MODEL_NAME = "ppo_pong_latest.zip"
BEST_MODEL_NAME = "best_model.zip"  # 由 EvalCallback 自动生成
VEC_PATH = "ppo_vecnormalize.pkl"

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
    env = gym.make("CarRacing-v3", continuous=True, render_mode=render_mode)
    if video_folder is not None:
        # 录制原始 96x96 画面,放在其他 wrapper 之前
        env = RecordVideo(env, video_folder, episode_trigger=lambda ep: True)
    env = ActionRepeat(env, repeat=4)
    env = ResizeObservation(env, (84, 84))
    env = GrayscaleObservation(env, keep_dim=True)
    return env

def build_eval_env(vecnorm_path=None, render_mode=None, video_folder=None, seed=0):
    venv = DummyVecEnv([lambda: Monitor(make_env(render_mode, video_folder))])
    venv.seed(seed)
    venv = VecFrameStack(venv, n_stack=4, channels_order="last")
    venv = VecTransposeImage(venv)
    if vecnorm_path and os.path.exists(vecnorm_path):
        venv = VecNormalize.load(vecnorm_path, venv)
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=False)
    venv.training = False
    venv.norm_reward = False
    return venv

def train_model(total_timesteps=200_000, continue_training=False, num_envs=4):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(TENSORBOARD_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, LATEST_MODEL_NAME)
    vecnorm_path = os.path.join(MODEL_DIR, VEC_PATH)

    print(f"=== 创建 {num_envs} 个并行训练环境与预处理流水线 ===")
    env = make_vec_env(make_env, n_envs=num_envs, seed=0, vec_env_cls=SubprocVecEnv)
    env = VecFrameStack(env, n_stack=4, channels_order="last")
    env = VecTransposeImage(env)
    env = VecNormalize(env, norm_obs=False, norm_reward=True)

    # ==================== 构建评估专用环境 ====================
    # 注意：EvalCallback 需要一个独立的评估环境（包装规则必须与训练环境完全一致）
    print("=== 创建评估专用环境 ===")
    eval_env = build_eval_env(seed=0)

    # ==================== 配置 EvalCallback ====================
    # 针对多进程环境，eval_freq 需要除以 num_envs（或直接估算全局总步数）
    eval_freq_steps = max(25_000 // num_envs, 1)


    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=MODEL_DIR,     # 最优模型保存路径（会自动保存为 best_model.zip）
        log_path=LOG_DIR,                   # 评估日志保存路径（会生成 evaluations.npz）
        eval_freq=eval_freq_steps,          # 每隔多少训练步数评估一次
        n_eval_episodes=10,                  # 每次评估跑 5 个回合取平均分
        deterministic=True,                 # 评估时使用确定性策略
        render=False
    )

    if continue_training and os.path.exists(model_path):
        print(f"=== 从已有模型继续训练: {model_path} ===")
        env = VecNormalize.load(vecnorm_path, env)
        env.training = True
        env.norm_reward = True
        model = PPO.load(model_path, env=env, verbose=1, device="mps", tensorboard_log=TENSORBOARD_DIR)
    else:
        print("=== 初始化并开始全新训练 PPO (CnnPolicy) 模型 ===")
        model = PPO(
            "CnnPolicy",
            env,
            learning_rate=lambda p: 1e-4 * p,
            n_steps=512,batch_size=256,n_epochs=8,
            gamma=0.99,gae_lambda=0.95,clip_range=0.2,
            ent_coef=0.0,target_kl=0.03,
            use_sde=True, sde_sample_freq=4,
            policy_kwargs=dict(log_std_init=-2),
            device="mps",verbose=1,
            tensorboard_log=TENSORBOARD_DIR
        )

    # 开始训练，通过 callback 传入回调函数
    model.learn(
        total_timesteps=total_timesteps,
        log_interval=1,
        reset_num_timesteps=not continue_training,
        callback=eval_callback  # <--- 接入评估回调
    )

    # 保存最终模型
    model.save(model_path)
    env.save(vecnorm_path)
    print(f"最终模型已成功保存至: {model_path}")
    env.close()
    eval_env.close()

def evaluate_model(num_episodes=3, use_best_model=True):
    """
    加载模型并启动可视化回放测试
    :param use_best_model: 若为 True 则优先加载 EvalCallback 自动保存的最优模型
    """
    # 如果开启了最优模型加载，则寻找 best_model.zip，否则加载默认的 ppo_carracing.zip
    model_name = BEST_MODEL_NAME if use_best_model else LATEST_MODEL_NAME
    model_path = os.path.join(MODEL_DIR, model_name)
    vecnorm_path = os.path.join(MODEL_DIR, VEC_PATH)

    if not os.path.exists(model_path):
        print(f"错误: 未找到模型文件 {model_path}，请先运行训练！")
        return

    print(f"=== 加载模型 [{model_name}] 并启动可视化回放 ===")
    eval_env = build_eval_env(vecnorm_path,render_mode="human" ,seed=43)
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

def main():
    # 1. 运行训练（训练中会自动评估并把最高分的模型保存在 models/best_model.zip）
    train_model(total_timesteps=500_000, continue_training=False, num_envs=8)

    # 2. 运行测试（优先加载刚才自动保存的最优模型进行可视化回放）
    evaluate_model(num_episodes=1, use_best_model=True)

if __name__ == "__main__":
    main()
