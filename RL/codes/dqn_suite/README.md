# dqn_suite:模块化 DQN 家族(支持 Atari / CarRacing / BipedalWalker)

纯 PyTorch + gymnasium 实现的 DQN 及常用改进,拆分为可独立复用的模块。
同一套代码、同一个入口,通过**环境预设**训练不同环境:

| 预设 | 环境 | 观测 | 动作 | 说明 |
|---|---|---|---|---|
| `cartpole` | CartPole-v1 | 4 维向量 | 2 | 几分钟可训练完,用来验证流程 |
| `pong` | ALE/Pong-v5 | 4×84×84 灰度 | 6 | 经典 Atari 基准 |
| `carracing` | CarRacing-v3(`continuous=False`) | 4×84×84 灰度 | 5 | 并行环境 + 动作重复 4 |
| `bipedalwalker` | BipedalWalker-v3 | 24 维向量 | 81(离散化) | 连续动作离散化,见下文 |

支持的算法组件(命令行开关自由组合):`--double`、`--dueling`、`--per`、`--noisy`。

## 目录结构

```
dqn_suite/
├── train.py                 # 训练入口(并行采样 / 评估 / best.pt / last.pt / 断点续训)
├── evaluate.py              # 评估与回放(渲染 / 录像),只靠 checkpoint 重建智能体
├── requirements.txt
├── dqn/
│   ├── config.py            # DQNConfig + 各环境预设 + 自动生成的命令行
│   ├── networks.py          # NoisyLinear / NatureCNN / MLPEncoder / QNetwork
│   ├── replay.py            # SumTree / ReplayBuffer(并行环境、uint8、PER、截断处理)
│   ├── agent.py             # DQNAgent:act / learn / sync_target / save / from_checkpoint
│   ├── utils.py             # 设备、种子、ε 调度、CSVLogger、evaluate
│   └── envs/
│       ├── wrappers.py      # ActionRepeat / GrayCrop / FrameStack / DiscretizeAction
│       ├── vec_env.py       # DummyVecEnv / SubprocVecEnv(自动重置、回合统计)
│       └── factory.py       # build_env / make_vec_env:按 env_kind 组装环境
└── tests/test_components.py # 组件测试
```

各模块的依赖方向(单向,无循环):

```
config ──► envs (factory/wrappers/vec_env)
   │
   ├──► networks ──► agent ──► train.py / evaluate.py
   └──► replay   ───────────────┘
```

想在自己的项目里复用:`replay.py` 和 `networks.py` 不依赖任何其他模块;`envs/` 只依赖 gymnasium;
`agent.py` 只依赖 `config` + `networks`。

## 安装

```bash
pip install torch numpy
pip install "gymnasium[box2d]"          # CarRacing / BipedalWalker(macOS 需先 brew install swig)
pip install "gymnasium[atari]" ale-py opencv-python   # 仅 Pong 等 Atari 需要
```

## 使用

```bash
python train.py --env cartpole                    # 先跑通流程
python train.py --env pong --double --dueling --per --lr 2.5e-5
python train.py --env carracing                   # 预设:Double + Dueling,4 个并行环境
python train.py --env bipedalwalker --per
python train.py --env carracing --device mps --num-envs 6 --lr 5e-5      # 命令行覆盖预设
python train.py --env bipedalwalker --env-kwargs '{"hardcore": true}'

# 断点续训(可同时延长总步数)
python train.py --resume runs/carracing/dqn_double_dueling_s0 --total-steps 2000000

# 评估 / 回放
python evaluate.py --run runs/carracing/dqn_double_dueling_s0 --episodes 10
python evaluate.py --run runs/bipedalwalker/dqn_double_dueling_s0 --render
python evaluate.py --run runs/pong/dqn_s0 --video-dir videos
```

配置优先级:**命令行 > (续训时的 config.json | 环境预设) > 默认值**。所有字段见 `dqn/config.py`,
任意字段都可通过 `--字段名`(下划线换成连字符)覆盖,布尔开关用 `--xxx / --no-xxx`。

输出目录 `runs/<env>/<run_name>/`:

```
config.json          # 本次运行的完整配置
train_episodes.csv   # 每个训练回合的 (timesteps, return, length)  ← 原始奖励
eval.csv             # 周期性评估的 (timesteps, mean_return, std_return)
best.pt              # 评估均值最高的权重(类似 SB3 的 EvalCallback best model)
last.pt              # 最近一次保存(续训用);Ctrl-C 时也会保存
```

## 设计要点

### 1. 步数口径
`total_steps`、`target_update`、`eps_decay_steps`、`learning_starts`、`buffer_size` 都按**所有并行环境合计的环境 step** 计;
`train_freq` 按**向量化 step 次数**计(一次 = `num_envs` 个环境 step)。
因此"每 4 个环境 step 更新 1 次"在不同预设里写法不同:Pong(`num_envs=1, train_freq=4`)、CarRacing(`num_envs=4, train_freq=1`)。

### 2. BipedalWalker:连续动作如何用 DQN
DQN 要对动作取 max,只能用于离散动作。`DiscretizeAction` 把每个关节离散成 `{-1, 0, +1}`,做笛卡尔积得到 3⁴ = 81 个动作。
- 动作数随维度**指数增长**:`--discretize-bins 5` 会得到 625 个动作,一般不可取;
- 这是一种"凑合"的做法。BipedalWalker 本质上更适合 TD3 / SAC / PPO,DQN 在这里更多是用来对比和学习;
  更合理的 DQN 扩展是 *Branching Dueling Q-Network*(每个关节一个输出分支,动作数线性增长),本项目未实现;
- 奖励:BipedalWalker 的摔倒惩罚是 −100,而正常前进每步只有约 +0.3,**不能做 sign 裁剪**;预设用 `reward_scale=0.1` 缩放,
  日志与评估里记录的始终是原始奖励。

### 3. CarRacing
- 使用 `continuous=False`(5 个离散动作:无操作 / 左转 / 右转 / 油门 / 刹车);
- 96×96×3 观测裁剪 `[:84, 6:90]` 并转灰度:去掉底部仪表盘,不需要缩放,因此不依赖 opencv;
- 动作重复 4 + 帧堆叠 4;奖励不做裁剪(每帧 −0.1、每个路面块约 +3 的量级本身就适中)。

### 4. 回放缓冲区(`replay.py`)
- 布局 `[T, N, ...]`(T 个时间槽位 × N 个并行环境),图像用 uint8 存储;
- **只存 s,不存 s'**:同一环境的 s' 就是下一个时间槽位的 s,内存减半;
  CarRacing 的 4×84×84 状态约 28 KB,`buffer_size=100000` 约 2.8 GB(内存紧张请调小 `--buffer-size`);
- 真正终止(`terminated`)用 `(1-d)` 屏蔽 bootstrap;
- **截断(`truncated` 且非 `terminated`)的 transition 不参与采样**:它的真实 s' 已丢失,
  而把它当作终止会把价值错误地置零。CarRacing 每回合恰好有一条被排除(约 0.4%),可忽略;
- PER 的 SumTree 叶子编号为 `t * N + n`;最新写入的一行暂不可采样(优先级先置 0,下一次写入后再启用)。

### 5. 并行环境
自写的 `DummyVecEnv` / `SubprocVecEnv`(spawn,macOS / MPS 安全),不依赖 gymnasium 的 vector API 版本差异。
约定:环境结束时**自动重置**,返回的 obs 是新回合的初始观测;回合回报与长度在 `info["episode"]`。
脚本必须有 `if __name__ == "__main__":` 保护(`train.py` 已有)。

### 6. 续训的限制
`last.pt` 保存网络、目标网络、优化器与已训练步数;**回放缓冲区不保存**(几 GB),续训后会重新填充,
期间沿用当前 ε(已衰减后的值)继续采样。

## 如何新增一个环境

1. 在 `dqn/envs/factory.py` 的 `build_env` 里加一个 `env_kind` 分支,返回**离散动作**环境;
   观测为 `(H, W)` 图像则接 `FrameStack`(得到 `(k, H, W)` uint8),为向量则直接返回;
2. 在 `dqn/config.py` 的 `PRESETS` 里加一组预设;
3. `python train.py --env <新预设>`。网络会根据观测形状自动选择 CNN 或 MLP。

## 测试

```bash
python -m tests.test_components
```

覆盖:配置解析、SumTree、回放缓冲区(均匀 / PER:s' 对齐、截断排除、最新行排除)、
包装器、Dummy 与 Subproc 向量环境一致性、各网络组合与 `learn` 步骤、三种环境的构造。

## 超参数说明

预设里的超参数是**合理的起点**,不是调优后的结果,请根据你的机器和目标继续调整。
CarRacing 与 BipedalWalker 用 DQN 通常需要数十万到数百万步,训练早期表现很差属于正常现象;
建议先用 `cartpole` 预设确认流程无误,再启动长训练,并多跑几个随机种子比较。

## 验证情况

以下均在 **CPU** 上真实运行过(Linux 沙箱,PyTorch 2.15,gymnasium 1.4):

- `python -m tests.test_components` 全部通过;
- `cartpole` 预设训练 4 万步:评估回报从约 70 升到最高 465,`evaluate.py` 加载 `best.pt` 得到 500;
  `--resume` 续训后 `best_eval` 保留、CSV 追加;
- `carracing`(2 个 Subproc 环境 + `--per --noisy`)、`bipedalwalker`(`--per`)、`pong`(`--double --dueling`)
  各跑了数千步的冒烟训练,训练 / 评估 / 存档 / `evaluate.py` 加载流程均正常。

**尚未验证**:长时间训练能否达到理想得分(预设超参数未经调优)、MPS / CUDA 设备、
`--render` 与 `--video-dir`(录像需要 moviepy)。请先在你的机器上用冒烟参数跑通,再开长训练。
