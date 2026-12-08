# rl_suite：A2C / PPO / SAC / TD3 × LunarLander / BipedalWalker / CarRacing / Hopper

纯 PyTorch 实现，不依赖 Stable-Baselines3。三个算法共用同一套环境、网络、缓冲区和日志模块。

## 安装
```bash
pip install torch "gymnasium[box2d,mujoco]" numpy matplotlib tensorboard
```
Box2D 编译失败时先 `pip install swig`。Hopper 优先用 `Hopper-v5`，不可用时自动回退 `Hopper-v4`。

## 运行
```bash
python train.py --algo ppo --env hopper                    # 1M 步，CPU 约 10 分钟量级
python train.py --algo sac --env bipedalwalker --seed 1
python train.py --algo td3 --env hopper                    # 30 万步即可，off-policy 样本效率高
python train.py --algo a2c --env lunarlander
python train.py --algo ppo --env carracing                 # 图像输入，建议 GPU / 多核
python train.py --algo ppo --env lunarlander --set n_envs=4 lr=1e-3 --total-steps 300000

# 评估 / 可视化
python train.py --algo ppo --env hopper --eval-only --checkpoint runs/hopper_ppo_s0/best.pt --render

# 学习曲线（多个种子取均值±标准差）
python plot.py runs/hopper_ppo_s0 runs/hopper_ppo_s1 runs/hopper_ppo_s2 --out hopper_ppo.png
```
输出在 `runs/<env>_<algo>_s<seed>/`：`progress.jsonl`（训练/评估曲线）、`best.pt`、`final.pt`，以及 TensorBoard 日志（若已安装）。

## 文件结构
| 文件 | 内容 |
|---|---|
| `envs.py` | 环境工厂、CarRacing 灰度+帧堆叠包装、同步 `VecEnv`（手动 autoreset、truncation 处理）、`VecNormalize` |
| `networks.py` | `ActorCritic`（A2C/PPO）、`SquashedGaussianActor` + `TwinQ`（SAC）、`NatureCNN` |
| `buffers.py` | `RolloutBuffer`（含 GAE）、`ReplayBuffer` |
| `onpolicy.py` | A2C/PPO 共用的采样 → GAE → update 骨架 |
| `offpolicy.py` | SAC/TD3 共用的回放缓冲区交互、动作缩放、训练循环、随机平移增强 |
| `a2c.py` / `ppo.py` / `sac.py` / `td3.py` | 各算法独有的 update 逻辑 |
| `configs.py` | 每个 (算法, 环境) 的默认超参数 |
| `train.py` / `plot.py` | 统一入口 / 画图 |

## 动作与观测的约定
| 环境 | 观测 | 动作 | A2C / PPO | SAC / TD3 |
|---|---|---|---|---|
| LunarLander-v3 | 8 维向量 | 离散(4) 或连续(2) | 默认离散，`--action-type continuous` 切换 | 自动用连续 |
| BipedalWalker-v3 | 24 维向量 | 连续(4) | ✓ | ✓ |
| Hopper-v5 | 11 维向量 | 连续(3) | ✓ | ✓ |
| CarRacing-v3 | 96×96 RGB → 灰度裁剪 4 帧栈 (4,84,96) | 连续(3)，也可离散(5) | 默认连续 | 连续 |

## 实现要点（适合课堂讲解）
- **truncation 与 termination 分开处理**：时间截断时 on-policy 用 `r += γ·V(s_final)`，SAC 只把 `terminated` 当作 done。
- **GAE**：`A2C` 默认 `gae_lambda=0.95`，设为 1.0 即经典 n-step 回报；`PPO` 同样使用 GAE。
- **PPO**：优势在 minibatch 内标准化；clip 目标；记录 `approx_kl` 与 `clip_frac`；可选 `target_kl` 提前停止。
- **连续动作**：A2C/PPO 用状态无关的 `log_std`；动作不在采样时裁剪，仅在送入环境时 clip，保证 log-prob 一致。
- **SAC**：tanh 压缩 + log-prob 修正、双 Q、目标网络软更新、自动温度（目标熵 = −|A|）。
- **TD3**：确定性 tanh 策略 + 探索噪声 `expl_noise=0.1`；目标动作加截断噪声（`policy_noise=0.2`，`noise_clip=0.5`）；目标值取双 Q 较小者；每 `policy_delay=2` 次 critic 更新才更新一次 actor 与全部目标网络。
- **像素版 SAC / TD3**：CNN 编码器只由 critic 损失更新，actor 使用 detach 的特征，并加随机平移增强（DrQ 风格）。
- **归一化**：向量观测默认 `VecNormalize`（PPO/A2C），统计量会随 checkpoint 一起保存，评估时自动恢复。

## 已知限制 / 注意
- 这里的 `VecEnv` 是单进程顺序执行，写法简单、行为确定。CarRacing 用 8 个环境时采样会成为瓶颈（Box2D 渲染较慢），需要更高吞吐可以换成 `SubprocVecEnv`/`gymnasium.vector.AsyncVectorEnv`。
- CarRacing 的像素版 SAC/TD3 内存占用大：默认缓冲区 3 万条约 2GB；调大 `buffer_size` 前请确认内存。CarRacing 上 PPO 通常比 SAC、A2C 更稳。
- 默认超参数是合理起点，不是精调结果；强化学习种子间方差大，请多跑几个 seed 再下结论。
- 开发环境中没有可用的 PyTorch，`envs.py`（四个环境、向量化、归一化、truncation）做过实际运行测试；网络、算法与训练循环经过静态检查，建议先用小步数冒烟测试：
  `python train.py --algo ppo --env lunarlander --total-steps 20000 --set eval_freq=10000`
