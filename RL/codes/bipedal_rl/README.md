# BipedalWalker-v3 强化学习：原生 PyTorch 实现 PPO / A2C / DDPG / TD3 / SAC

在 Gymnasium 的 `BipedalWalker-v3` 连续控制环境上，用纯 PyTorch 从零实现五种经典深度强化学习算法，**不依赖 Stable-Baselines3**。所有算法共用同一套基础设施（多进程环境、归一化、评估、检查点），每个算法文件只保留与算法本身相关的几十行代码，便于教学时逐个对照阅读。

- 覆盖两大类算法：on-policy（A2C、PPO）与 off-policy（DDPG、TD3、SAC）
- 与 SB3 对齐的细节：`VecNormalize` 式的观测/奖励归一化、正交初始化、线性学习率衰减、GAE、TimeLimit 截断 bootstrap
- 统一入口 `run.py`：训练、断点续训、最佳模型保存、可视化回放
- 兼容 TensorBoard（未安装时自动跳过）

## 目录

1. [算法原理概述](#1-算法原理概述)
2. [BipedalWalker-v3 环境简介](#2-bipedalwalker-v3-环境简介)
3. [项目实现](#3-项目实现)
4. [参考文献](#4-参考文献)

---

## 1. 算法原理概述

### 1.1 背景：两族算法

强化学习的目标是学习策略 $π(a|s)$，最大化折扣回报 $G_t = Σ γ^k · r_{t+k}$。本项目的五个算法都属于 actor-critic：actor 负责决策，critic 负责评估，区别在于**数据怎么用**和**critic 评估什么**。

|        | on-policy（A2C、PPO）        | off-policy（DDPG、TD3、SAC） |
| ------ | ------------------------- | ------------------------ |
| 数据来源   | 必须由当前（或几乎当前）策略采样          | 任意历史策略采样的经验都可以复用         |
| 数据利用   | 采一批、用完即丢（PPO 复用若干个 epoch） | 存入回放池，反复采样               |
| critic | 状态价值 `V(s)`               | 动作价值 `Q(s, a)`           |
| 样本效率   | 较低                        | 较高                       |
| 稳定性    | 通常更稳、超参更宽容                | 对超参和过估计更敏感               |

### 1.2 A2C 与 PPO（`on_policy.py`）

**网络**：策略网络 `π`（MLP 输出高斯均值 μ）与价值网络 `V`（MLP 输出标量）相互独立，不共享参数。标准差由与状态无关的可学习参数 `log_std` 给出。

**采样与 GAE**：并行收集 `n_steps × num_envs` 条轨迹，用广义优势估计（GAE）计算优势：


$$δ_t = r_t + γ·V(s_{t+1}) − V(s_t)$$
$$A_t = δ_t + (γλ)·δ_{t+1} + (γλ)²·δ_{t+2} + ...$$
$$R_t = A_t + V(s_t)          $$

λ 在偏差与方差之间折中：λ=0 退化为单步 TD（低方差、高偏差），λ=1 退化为蒙特卡洛回报。

**A2C**：每个 rollout 只做一次梯度更新（数据只用一次，所以不需要修正项）：

$$L = −E[ A·log π(a|s) ] + c_v·E[(V(s) − R)²] − c_e·E[H(π)]$$

数据一用即弃，所以步长不能大，靠"短 rollout（8 步）+ 多并行环境（16 个）"保持稳定。

**PPO**：同一批数据做多个 epoch 的 minibatch 更新。反复使用数据意味着当前策略已偏离采样时的策略，因此引入概率比 $r = π_{new}(a|s) / π_{old}(a|s)$，并用 clip 把更新限制在"信任区域"内：

$$L_{clip} = −E[ min( r·A,  clip(r, 1−ε, 1+ε)·A ) ]$$


代码里记录的 $approx_{kl}$与 $clip_{frac}$用来观察策略是否更新过猛。

### 1.3 DDPG 与 TD3（`ddpg.py`、`td3.py`）

**DDPG** 学习确定性策略 `a = μ(s)` 和动作价值 `Q(s, a)`：

```
critic:  最小化 (Q(s,a) − y)²，   y = r + γ(1−d)·Q′(s′, μ′(s′))
actor :  最大化 Q(s, μ(s))        # 梯度 ∇θ Q = ∇ₐQ · ∇θ μ，沿 critic 反传到 actor
目标网络: θ′ ← τθ + (1−τ)θ′       # Polyak 软更新，避免"追着自己的估计跑"
探索   : 在动作上加高斯噪声
```

DDPG 的弱点：单个 Q 网络会系统性过估计，而 actor 恰好去最大化 Q，等于放大误差。

**TD3** 在 DDPG 上增加三个技巧：

1. **Clipped double-Q**：两个独立 critic，目标取 `min(Q1′, Q2′)`，抑制过估计
2. **目标策略平滑**：目标动作 `ã = clip(μ′(s′) + clip(ε, −c, c), −1, 1)`，使 Q 在动作维度上更平滑
3. **延迟策略更新**：critic 每更新 `policy_delay`（默认 2）次，actor 和目标网络才更新一次；actor 损失只用 Q1

### 1.4 SAC（`sac.py`）

SAC 采用**最大熵**目标 $J = E[ Σ r_t + α·H(π(·|s_t)) ]$：在回报相近时，策略倾向于更随机，探索来自策略自身，无需额外噪声。

```
策略   : a = tanh(μ + σ·ε)，ε ~ N(0, I)    # 重参数化，梯度可穿过采样；log π 带 tanh 修正项
critic : y = r + γ(1−d)·( min(Q1′, Q2′)(s′, a′) − α·log π(a′|s′) ),  a′ ~ π(·|s′)
actor  : 最小化 E[ α·log π(a|s) − min(Q1, Q2)(s, a) ]
温度 α  : 最小化 −α·( log π + H̄ )，目标熵 H̄ = −动作维度 = −4（自动调节）
```

策略熵低于目标时 α 增大（更鼓励探索），高于目标时 α 减小。SAC 没有目标策略网络；评估时取确定性动作 `tanh(μ)`。

### 1.5 对照

| | A2C | PPO | DDPG | TD3 | SAC |
|---|---|---|---|---|---|
| 策略类型 | 随机（高斯） | 随机（高斯） | 确定性 | 确定性 | 随机（tanh 高斯） |
| 价值函数 | V | V | Q | 双 Q | 双 Q |
| 目标网络 | 无 | 无 | actor + critic | actor + 双 critic | 双 critic |
| 数据利用 | 用 1 次 | 复用约 10 个 epoch | 回放池 | 回放池 | 回放池 |
| 探索 | 策略方差 | 策略方差 | 外加高斯噪声 | 外加高斯噪声 | 策略方差 + 熵正则 |
| 稳定性手段 | GAE、梯度裁剪 | clip、GAE、梯度裁剪 | 目标网络 | 双 Q、延迟更新、目标平滑 | 双 Q、软目标、自动 α |

> 在 BipedalWalker 上，SAC 和 TD3 的样本效率通常最高，PPO 更稳但需要更多步数，A2C 与 DDPG 对超参更敏感。具体名次取决于超参与随机种子，建议多种子对比。

---

## 2. BipedalWalker-v3 环境简介

`BipedalWalker-v3` 是 Gymnasium 中基于 Box2D 物理引擎的**连续控制**任务：控制一个双足机器人在随机生成的崎岖地形上向右行走。每个回合地形都不同，机器人需要学会协调四个关节、保持躯干平衡。

| 项目 | 说明 |
|---|---|
| 观测空间 | `Box(24,)` 连续向量 |
| 动作空间 | `Box(-1, 1, (4,))`：两条腿的髋关节、膝关节力矩 |
| 奖励 | 向前移动获得正奖励（走到终点累计约 300 分）；摔倒 −100；施加关节力矩有少量能耗惩罚 |
| 回合终止 | 躯干触地（terminated）或走到最右端；v3 的时间上限为 1600 步（truncated） |
| 通关标准 | 连续 100 个回合平均得分 ≥ 300 |

**观测的 24 维**：

| 索引 | 含义 |
|---|---|
| 0–3 | 躯干角度、角速度、水平速度、垂直速度 |
| 4–7 | 腿 1 的髋关节角度与角速度、膝关节角度与角速度 |
| 8 | 腿 1 是否触地 |
| 9–12 | 腿 2 的髋关节角度与角速度、膝关节角度与角速度 |
| 13 | 腿 2 是否触地 |
| 14–23 | 10 个激光雷达测距值（前方地形） |

**为什么适合做算法对照**：

- 低维、连续动作，MLP 就能解，不需要卷积网络，训练成本低
- 稀疏的大额惩罚（摔倒 −100）与密集的小额奖励并存，对奖励缩放和价值估计比较敏感
- 有 TimeLimit 截断，是讲解"terminated 与 truncated 区别"的好例子
- 另有 `BipedalWalkerHardcore-v3`（带梯子、树桩、陷阱），难度显著更高，可作为进阶挑战

**安装**：该环境依赖 Box2D，需要先安装 swig：

```bash
pip install swig
pip install "gymnasium[box2d]"
```

---

## 3. 项目实现

### 3.1 目录结构

```
bipedal_rl/
├── rl_common.py     # 公用基础设施（与算法无关）
├── on_policy.py     # on-policy 公用：ActorCritic、rollout 采样 + GAE、训练循环
├── off_policy.py    # off-policy 公用：回放池、网络组件、Agent 基类、训练循环
├── ppo.py           # PPO：clip 目标 + 多 epoch minibatch
├── a2c.py           # A2C：单次梯度更新 + RMSprop
├── ddpg.py          # DDPG
├── td3.py           # TD3
├── sac.py           # SAC（自动温度）
├── run.py           # 统一命令行入口
└── README.md
```

运行后会生成：

```
models/<algo>/last.pt         # 训练结束时的检查点
models/<algo>/best.pt         # 评估得分最高的检查点
tensorboard_logs/<algo>/      # TensorBoard 日志
```

### 3.2 模块依赖与分层

```mermaid
graph TD
    C[rl_common.py] --> ON[on_policy.py]
    C --> OFF[off_policy.py]
    ON --> PPO[ppo.py]
    ON --> A2C[a2c.py]
    OFF --> DDPG[ddpg.py]
    OFF --> TD3[td3.py]
    OFF --> SAC[sac.py]
    PPO --> RUN[run.py]
    A2C --> RUN
    DDPG --> RUN
    TD3 --> RUN
    SAC --> RUN
```

**分层思路**：把"所有算法都要做的事"沉到下层，把"算法之间真正不同的地方"留在最上层。

| 层 | 文件 | 职责 |
|---|---|---|
| 基础设施 | `rl_common.py` | `SubprocVecEnv`、`VecNormalizer`、`mlp`、`Logger`、`Evaluator`、检查点存取、回放 `play` |
| 训练骨架 | `on_policy.py` / `off_policy.py` | 两个通用训练循环：`train_on_policy`、`train_off_policy` |
| 算法 | `ppo.py` … `sac.py` | 只写 `update`（或 Agent 类）和默认超参 |

两个训练循环的执行流程：

```mermaid
flowchart LR
    subgraph on-policy
    A1[并行采样 T×N 步] --> A2[归一化 + 截断 bootstrap]
    A2 --> A3[GAE 优势估计]
    A3 --> A4[update_fn：PPO 多 epoch / A2C 单步]
    A4 --> A1
    end
    subgraph off-policy
    B1[并行与环境交互] --> B2[写入回放池]
    B2 --> B3[采样 batch]
    B3 --> B4[agent.update]
    B4 --> B1
    end
```

### 3.3 关键实现细节

1. **多进程向量化环境**：`SubprocVecEnv` 基于 `spawn` 与 Pipe 实现（macOS / Linux 均安全）。环境在子进程内自动 reset，并在 `info` 中回传 `terminal_obs`、`terminated`、`truncated` 与回合统计。
2. **terminated 与 truncated 的区别**：TimeLimit 截断不是真正终止，价值估计仍应 bootstrap。on-policy 里，截断时把 `γ·V(s_terminal)` 加到奖励上；off-policy 里，回放池只存 `terminated`，`next_obs` 取真实的终止观测（`parse_transition`）。
3. **VecNormalizer**：观测用滑动均值/方差归一化并 clip；奖励按折扣回报的标准差缩放。两个开关为 `False` 时退化为恒等映射，所以 off-policy 算法可以统一使用同一接口。
4. **on-policy 归一化**：采样用 `update_obs`（更新统计量），评估、回放与终止观测用 `normalize_obs`（只变换、不更新）。
5. **off-policy 默认不做归一化**：回放池里的旧样本与最新统计量不一致，会引入偏差。
6. **动作约定**：off-policy 的 agent 内部动作统一在 `[-1, 1]`，由训练循环映射到环境真实的动作范围；on-policy 缓冲区保存**未裁剪**的动作（保证 log-prob 正确），送入环境前再 clip。
7. **初始化**：与 SB3 一致的正交初始化（隐藏层 gain=√2，策略头 0.01，价值头 1）；off-policy 使用 PyTorch 默认初始化。
8. **学习率**：on-policy 默认线性衰减到 0（等价于 SB3 的 `linear_schedule`）。
9. **最佳模型**：`Evaluator` 每隔 `eval_freq` 步用确定性策略评估若干回合，得分刷新纪录时保存 `best.pt`。检查点**连同当时的归一化统计量一起保存**，保证回放时输入分布与训练一致。
10. **断点续训**：恢复网络、目标网络、优化器、归一化统计量和全局步数；`--steps` 表示"再训练多少步"。off-policy 的回放池不保存（体积太大），续训时会先用当前策略重新填充，不再使用随机预热。

### 3.4 快速开始

**环境依赖**

```bash
pip install torch numpy "gymnasium[box2d]"
pip install tensorboard      # 可选
```

**训练**

```bash
python run.py --algo ppo                       # 训练后自动可视化回放
python run.py --algo sac --steps 300000        # 指定训练步数
python run.py --algo td3 --seed 1 --no-render  # 只训练，不回放
python run.py --algo ppo --resume --steps 500000   # 断点续训：再训练 50 万步
```

**回放与监控**

```bash
python run.py --algo sac --play                # 回放 best.pt
python run.py --algo sac --play --last         # 回放最终模型
tensorboard --logdir tensorboard_logs          # 对比各算法曲线
```

**命令行参数**

| 参数 | 说明 |
|---|---|
| `--algo` | `ppo` / `a2c` / `ddpg` / `td3` / `sac`（必填） |
| `--steps` | 本次运行训练的环境步数 |
| `--num-envs` | 并行环境数 |
| `--seed` | 随机种子 |
| `--device` | `auto` / `cpu` / `cuda` / `mps`（auto 仅在有 CUDA 时用 GPU） |
| `--resume` | 从 `last.pt` 续训 |
| `--play` | 只回放，不训练 |
| `--last` | 回放 `last.pt` 而不是 `best.pt` |
| `--episodes` | 回放回合数，默认 3 |
| `--no-render` | 训练结束后不回放 |

**在代码中调用**（注意需要 `if __name__ == "__main__":` 保护，因为使用了多进程）：

```python
from sac import Config, train

if __name__ == "__main__":
    cfg = Config(total_timesteps=300_000, seed=1)
    train(cfg)
```

TensorBoard 中的主要曲线：`rollout/ep_rew_mean`（训练回合平均回报）、`eval/mean_reward`（评估回报）、`train/*`（各算法的损失与诊断量）。

### 3.5 默认超参数

通用设置：每 10000 步评估一次，每次 5 个回合；日志每 10000 步打印一次。

| | PPO | A2C | DDPG | TD3 | SAC |
|---|---|---|---|---|---|
| 并行环境数 | 4 | 16 | 1 | 1 | 1 |
| 训练步数 | 1M | 2M | 500k | 500k | 500k |
| 网络 | 64-64 tanh | 64-64 tanh | 400-300 ReLU | 400-300 ReLU | 256-256 ReLU |
| 学习率 | 3e-4（线性衰减） | 9.6e-4（线性衰减） | 1e-3 | 1e-3 | 3e-4 |
| 优化器 | Adam | RMSprop | Adam | Adam | Adam |
| γ | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| 其他 | `n_steps=2048`，batch 64，10 epochs，clip 0.2，λ=0.95 | `n_steps=8`，λ=0.9，`vf_coef=0.4`，优势标准化 | 噪声 σ=0.1，τ=0.005 | 噪声 σ=0.1，目标噪声 0.2（clip 0.5），延迟 2，τ=0.005 | 自动 α（初值 1.0），目标熵 −4，τ=0.005 |
| 回放池 / batch | — | — | 300k / 256 | 300k / 256 | 300k / 256 |
| 预热步数 | — | — | 10k | 10k | 10k |

PPO 的默认值与原 SB3 脚本保持一致；A2C 参考 RL Zoo 的 BipedalWalker 设置（未启用 gSDE）。其余算法使用常见默认值，可按需调整。

### 3.6 扩展新算法

**新增 on-policy 算法**：在新文件里提供 `Config`、`make_optimizer`、`update`，再调用 `train_on_policy`：

```python
# my_algo.py
from dataclasses import dataclass
from on_policy import OnPolicyConfig, train_on_policy, build_on_policy_act_fn

ALGO = "my_algo"
build_act_fn = build_on_policy_act_fn

@dataclass
class Config(OnPolicyConfig):
    ...

def make_optimizer(params, cfg): ...
def update(ac, optimizer, data, cfg, device): ...   # data 含 obs/actions/logp/adv/returns
def train(cfg=None, continue_training=False):
    train_on_policy(ALGO, cfg or Config(), make_optimizer, update, continue_training)
```

**新增 off-policy 算法**：继承 `OffPolicyAgent`，实现 `select_action` 与 `update`，并把所有网络（含目标网络）和优化器登记到 `self.nets` / `self.optimizers`，检查点存取会自动覆盖它们：

```python
class MyAgent(OffPolicyAgent):
    def __init__(self, obs_dim, act_dim, cfg, device): ...
    def select_action(self, obs, deterministic=False): ...   # (N, obs_dim) -> (N, act_dim)，范围 [-1, 1]
    def update(self, batch): ...                             # batch: obs/actions/rewards/next_obs/terminated
```

最后把模块名加入 `run.py` 的 `ALGOS` 列表即可。

### 3.7 已知限制与可改进方向

- off-policy 默认不做观测归一化；如需启用，需在回放池中保存原始观测并在采样时用最新统计量归一化。
- 回放池不随检查点保存，续训时需要重新填充。
- 评估只用单个环境、5 个回合，`best.pt` 的选择带有一定噪声；可增加评估回合数或做多种子平均。
- 未实现 gSDE（状态依赖探索）、优先经验回放、n-step 回报等扩展。
- 小型 MLP 在 CPU 上通常不比 GPU/MPS 慢；`--device auto` 只在有 CUDA 时使用 GPU。
- 想提高 off-policy 的墙钟速度，可设置 `num_envs=4` 并将 `gradient_steps` 设为 4，保持更新次数与数据量之比为 1。

---

## 4. 参考文献

- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015（GAE）
- Mnih et al., *Asynchronous Methods for Deep Reinforcement Learning*, 2016（A3C / A2C）
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017（PPO）
- Lillicrap et al., *Continuous Control with Deep Reinforcement Learning*, 2015（DDPG）
- Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods*, 2018（TD3）
- Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, 2018（SAC）
- Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, 2018（SAC 自动温度）
- Gymnasium 文档：Box2D / Bipedal Walker
