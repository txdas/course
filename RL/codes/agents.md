# 强化学习教材配套实验指南

本仓库为《强化学习》教材的配套实践课程指南。所有实验均基于 **Gymnasium** 仿真环境构建，旨在通过**统一的智能体接口与训练评估管线**，弱化工程脚手架差异，帮助学习者聚焦于各经典强化学习算法的采样策略、价值估计与参数更新机制。

## 一、 技术栈与公共架构规范

### 1. 核心依赖库

请确保运行环境中已安装以下 Python 科学计算与深度学习库（注意 `LunarLander-v3` 需额外安装 `box2d` 依赖）：

* `gymnasium[box2d]`：提供标准化的强化学习交互环境（统一使用 `reset(seed=...)` 与 `step(action)` 返回的五元组 `(obs, reward, terminated, truncated, info)`）。

* `torch`：用于构建与训练深度强化学习中的价值网络（Critic）和策略网络（Actor）。

* `numpy`：用于表格型算法（MC、TD）的 $Q$ 表维护及数组运算。

* `pandas`：用于结构化记录训练过程中的每回合指标并导出 CSV 文件。

* `tqdm`：用于实时展示训练进度、滑动平均奖励及关键损失变化。

* `matplotlib`：用于绘制训练结束后的每回合奖励变化曲线及多算法对比图。

### 2. 推荐目录结构

```
rl_experiments/
├── readme.md               # 本实验指南
├── requirements.txt        # 依赖清单
├── core/
│   ├── base_agent.py       # 统一智能体抽象基类 BaseAgent
│   ├── trainer.py          # 统一训练循环、tqdm 进度展示与 pandas 日志记录
│   └── plotter.py          # matplotlib 奖励曲线与平滑对比绘图工具
└── experiments/
    ├── exp01_mc.py         # 第1章：蒙特卡洛方法 (Blackjack-v1)
    ├── exp02_td.py         # 第2章：时序差分学习 (CliffWalking-v1)
    ├── exp03_dqn.py        # 第3章：深度 Q 网络 (CartPole-v1)
    ├── exp04_reinforce.py  # 第4章：策略梯度 REINFORCE (CartPole-v1)
    ├── exp05_a2c.py        # 第5章：优势演员-评论家 A2C (LunarLander-v3 连续动作)
    └── exp06_ppo.py        # 第6章：近端策略优化 PPO (LunarLander-v3 连续动作)

```

### 3. 统一智能体接口（`BaseAgent`）

所有章节的智能体均需继承 `BaseAgent` 并实现一致的方法签名，使上层训练器无需针对具体算法编写分支逻辑：

```
from abc import ABC, abstractmethod
from typing import Any, Dict

class BaseAgent(ABC):
    @abstractmethod
    def select_action(self, obs: Any, training: bool = True) -> Any:
        """
        根据当前观测选择或采样动作。
        - training=True：开启探索（如 epsilon-greedy 或从策略分布中随机采样）。
        - training=False：关闭探索（如贪心选择最大 Q 值动作或输出策略分布的均值）。
        """

    @abstractmethod
    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        基于一批轨迹、经验回放样本或 rollout 数据更新模型参数。
        返回包含标量损失、探索率或统计指标的字典，供 tqdm 与 pandas 记录。
        """

    def save(self, path: str) -> None:
        """可选：保存 Q 表或 PyTorch 模型权重"""

    def load(self, path: str) -> None:
        """可选：加载 Q 表或 PyTorch 模型权重"""

```

### 4. 训练过程展示与可视化统一要求

1. **运行进程展示（`tqdm` + `pandas`）**：

   * 训练循环需使用 `tqdm` 进度条，并通过 `set_postfix()` 实时刷新**当前回合/总步数、近 50/100 回合滑动平均奖励、探索率（**$\epsilon$**）或核心 Loss**。

   * 使用 `pandas.DataFrame` 按回合记录 `episode`、`reward`、`moving_avg_reward`、`episode_len` 及算法特有指标，训练结束后保存至 `logs/` 目录。

2. **每回合奖励可视化（`matplotlib`）**：

   * 训练结束后必须调用统一绘图模块生成奖励曲线图。

   * 图像须同时包含**每回合原始奖励（半透明折线）**与**滑动平均奖励曲线（实线）**，并明确标注坐标轴名称（Episode / Total Reward）、图例、算法名称及环境名称。

3. **训练后策略在实际环境中的运行效果验证（统一测试规范）**：

   * **关闭探索模式评估**：训练完成后，必须将智能体切换至评估/推理模式（`select_action(obs, training=False)`，即表格/DQN 执行贪心动作、策略网络/AC/PPO 执行确定性均值或最大概率动作，且不再调用 `update`），在独立测试种子下运行若干评估回合（建议至少 10～20 回合，离散随机环境如 `Blackjack-v1` 可适当增加至 500 回合以上）。

   * **定量与过程指标输出**：使用 `tqdm` 展示评估回合进度，用 `pandas` 汇总各评估回合的 `eval_episode`、`eval_reward`、`eval_len`，并打印**评估平均奖励、奖励标准差、平均回合步数**（与训练末期滑动平均奖励进行对照，验证策略是否真正收敛且泛化稳定）。

   * **实际运行效果呈现方式**：

     * **动态过程演示**：在本地交互或桌面环境下，支持创建带渲染参数的环境（如 `gym.make(..., render_mode="human")`）运行演示回合，直观观察智能体在真实环境中的控制表现（如 `CartPole-v1` 保持直立时长、`CliffWalking-v1` 实际走过的网格路径、`LunarLander-v3` 着陆姿态与倒立摆稳定状态）。

     * **无图形界面/批量留存**：在无显示器的服务器或自动化批处理环境中，可采用 `render_mode="rgb_array"` 采集关键帧或导出评估结果图表/轨迹摘要，确保实验在任何运行环境下均可完整复现与检验。

## 二、 各章节实验环境与具体设计

### 实验总览表

| 章节 | 算法名称 | 指定 Gymnasium 环境 | 动作空间类型 | 核心机制验证点 | 
| ----- | ----- | ----- | ----- | ----- | 
| **第 1 章** | 蒙特卡洛方法 (MC Control) | `Blackjack-v1` | 离散动作 (`Discrete(2)`) | 完整回合回报 $G_t$ 计算、无模型价值估计、$\epsilon$-贪心探索 | 
| **第 2 章** | 时序差分学习 (SARSA & Q-Learning) | `CliffWalking-v1` | 离散动作 (`Discrete(4)`) | 单步自举（TD Target）、同策略安全路径与异策略最优路径对比 | 
| **第 3 章** | 深度 Q 网络 (DQN) | `CartPole-v1` | 离散动作 (`Discrete(2)`) | 经验回放（Replay Buffer）、目标网络（Target Network）延迟更新 | 
| **第 4 章** | 策略梯度 (REINFORCE) | `CartPole-v1` | 离散动作 (`Discrete(2)`) | 蒙特卡洛策略梯度、折扣回报标准化（Baseline 降方差） | 
| **第 5 章** | 优势演员-评论家 (A2C) | `LunarLander-v3` (`continuous=True`) | 连续动作 (`Box(2,)`) | 连续高斯策略输出、Actor-Critic 双网络协同、优势函数与熵正则 | 
| **第 6 章** | 近端策略优化 (PPO) | `LunarLander-v3` (`continuous=True`) | 连续动作 (`Box(2,)`) | 连续动作边界缩放、重要性采样比率裁剪（Clip）、GAE 优势估计 | 

### 第 1 章：蒙特卡洛方法（Monte Carlo Control）

* **实验环境**：`gym.make("Blackjack-v1", sab=True)`

  * 状态空间：三元组 `(玩家当前点数, 庄家明牌点数, 是否有可用 Ace)`。

  * 动作空间：`0`（停牌 Stick）、`1`（要牌 Hit）。

* **智能体实现要求**：

  * 维护字典或三维 NumPy 数组形式的动作价值表 $Q(s, a)$ 与访问计数 $N(s, a)$。

  * `select_action`：基于 $Q(s, a)$ 实现 $\epsilon$-贪心策略；`training=False` 时执行纯贪心策略。

  * `update`：接收**整条完整回合轨迹** `[(s_0, a_0, r_1), ..., (s_{T-1}, a_{T-1}, r_T)]`，从后向前计算折扣回报 $G_t = r_{t+1} + \gamma G_{t+1}$，按首次访问（First-Visit）或每次访问（Every-Visit）增量更新 $Q(s_t, a_t)$。

* **过程展示与绘图要求**：

  * `tqdm` 进度条实时显示当前回合数、近 1000 回合平均奖励（胜率参考）及当前 $\epsilon$。

  * 使用 `matplotlib` 绘制每回合奖励（或百回合窗口平均奖励）随训练回合数的变化曲线，观察策略从随机探索向基本策略收敛的过程。

### 第 2 章：时序差分学习（SARSA 与 Q-Learning）

* **实验环境**：`gym.make("CliffWalking-v1")`

  * 状态空间：离散网格位置 `Discrete(48)`。

  * 动作空间：`Discrete(4)`（上、右、下、左）。

* **智能体实现要求**：

  * 同时实现 `SARSAAgent` 与 `QLearningAgent` 两个子类，共享 $Q \in \mathbb{R}^{48 \times 4}$ 表格结构。

  * `select_action`：采用 $\epsilon$-贪心策略采样动作。

  * `update`：接收单步转移数据 `(s, a, r, next_s, next_a, done)`：

    * **SARSA（同策略）**：$`Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma Q(\text{next\_s}, \text{next\_a}) - Q(s, a)\big]`$

    * **Q-Learning（异策略）**：$`Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma \max_{a'} Q(\text{next\_s}, a') - Q(s, a)\big]`$

* **过程展示与绘图要求**：

  * `tqdm` 动态展示回合数、单回合累计奖励及近 50 回合平均奖励。

  * 使用 `matplotlib` 在同一画布中绘制 **SARSA 与 Q-Learning 的每回合奖励变化曲线**，对比分析为何训练期 Q-Learning 因 $\epsilon$-探索频繁掉入悬崖导致训练曲线波动大、平均奖励低于 SARSA，而评估期却能走出贴近悬崖的最短路径。

### 第 3 章：深度 Q 网络（DQN）

* **实验环境**：`gym.make("CartPole-v1")`

  * 状态空间：4 维连续观测 `Box(4,)`（小车位置、速度、摆杆角度、角速度）。

  * 动作空间：`Discrete(2)`（向左推、向右推）。

* **智能体实现要求**：

  * 使用 PyTorch 构建多层感知机（MLP）作为 `policy_net` 与 `target_net`，并实现固定容量的循环经验回放池（Replay Buffer）。

  * `select_action`：以概率 $\epsilon$ 随机探索，否则将状态转为 `torch.Tensor` 输入 `policy_net` 取 $\arg\max_a Q_\theta(s, a)$。

  * `update`：从回放池随机采样一个 mini-batch `(s, a, r, next_s, done)`，计算 TD 目标 $`y = r + \gamma (1 - \text{done}) \max_{a'} Q_{\theta^-}(\text{next\_s}, a')`$，最小化 Smooth L1 Loss 或 MSE Loss 更新 `policy_net`，并按固定步数同步 `target_net`。

* **过程展示与绘图要求**：

  * `tqdm` 展示当前总交互步数、回合奖励、近 50 回合滑动平均奖励、当前 $\epsilon$ 与 TD Loss。

  * 使用 `matplotlib` 绘制每回合奖励变化曲线，并标注 `475.0` 的环境求解参考线；建议附加一组**消融对比**（如去除 Target Network 或减小 Replay Buffer），验证稳定机制的作用。

### 第 4 章：策略梯度（REINFORCE）

* **实验环境**：`gym.make("CartPole-v1")`

* **智能体实现要求**：

  * 构建策略网络 $\pi_\theta(a \mid s)$，输出 2 维 logits 并构造 `torch.distributions.Categorical` 分布。

  * `select_action`：训练模式下按分布采样动作并记录对应的 `log_prob`；评估模式下取概率最大的确定性动作。

  * `update`：在完整回合结束后，计算各时间步折扣回报 $G_t$ 并进行标准化处理 $\hat{G}_t = \frac{G_t - \mu_G}{\sigma_G + 10^{-8}}$，通过梯度下降最小化策略损失：
    

    ```math
    \mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) \cdot \hat{G}_t
    ```

* **过程展示与绘图要求**：

  * `tqdm` 展示当前回合数、回合步数（即奖励）、滑动平均奖励与 Policy Loss。

  * 使用 `matplotlib` 绘制每回合奖励变化曲线，可对比“是否使用回报标准化”对高方差震荡的缓解效果。

### 第 5 章：优势演员-评论家（A2C）

* **实验环境**：`gym.make("LunarLander-v3", continuous=True)`

  * 状态空间：8 维连续观测 `Box(8,)`（坐标、线速度、角度、角速度、左右着陆腿触地标志）。

  * 动作空间：2 维连续动作 `Box(-1.0, 1.0, shape=(2,))`（主引擎推力与侧向引擎推力）。

* **智能体实现要求**：

  * 设计 **Actor-Critic** 网络结构（可采用双独立网络或共享特征提取层）：

    * **Actor**：输出连续动作的高斯分布均值 $\mu_\theta(s)$ 与对数标准差 $\log \sigma_\theta$，构建 `Normal` 分布（注意对采样动作做 `clamp(-1.0, 1.0)` 边界裁剪以适配环境）。

    * **Critic**：输出标量状态价值估计 $V_\phi(s)$。

  * `select_action`：训练时从正态分布采样连续动作向量；评估时直接输出确定性均值动作 $\mu_\theta(s)$（裁剪至 `[-1, 1]`）。

  * `update`：基于收集的一批 n-step 或完整 rollout 数据，计算目标回报 $R_t$ 与优势函数 $A_t = R_t - V_\phi(s_t)$，联合优化 Actor 损失、Critic 均方误差损失及策略熵正则项（鼓励连续空间充分探索）。

* **过程展示与绘图要求**：

  * `tqdm` 展示迭代轮次、近 50 回合平均奖励、Actor Loss、Critic Loss 与策略熵（Entropy）。

  * 使用 `matplotlib` 绘制每回合奖励变化曲线（标注 `200.0` 安全着陆基准线），观察飞行器从坠毁（负分）逐步学会悬停与平稳着陆（正分）的学习过程。

### 第 6 章：近端策略优化（PPO）

* **实验环境**：`gym.make("LunarLander-v3", continuous=True)`

  * 状态空间：8 维连续观测 `Box(8,)`（坐标、线速度、角度、角速度、左右着陆腿触地标志）。

  * 动作空间：2 维连续动作 `Box(-1.0, 1.0, shape=(2,))`（主引擎推力与侧向引擎推力）。

* **智能体实现要求**：

  * **Actor-Critic 连续控制网络**：Actor 输出动作均值 $\mu_\theta(s)$（经 `tanh` 缩放至 `[-1.0, 1.0]`）与可学习的对数标准差 $\log \sigma$，构建连续正态分布；Critic 输出状态价值 $V_\phi(s)$。

  * `select_action`：训练时采样连续推力动作并记录旧策略下的 `log_prob_old`；评估时输出均值动作。

  * `update`：收集固定步数的 rollout 轨迹后，利用广义优势估计（GAE）计算优势 $\hat{A}_t$ 与目标价值 $V_t^{\text{targ}}$，随后对同一批数据进行 `K` 个 epoch 的 mini-batch 复用更新：
    

    ```math
    L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\big(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big) \right], \quad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
    ```

    
    同时结合 Critic 价值损失与熵正则完成反向传播。

* **过程展示与绘图要求**：

  * `tqdm` 展示 rollout 批次进度、近 50 回合平均奖励（从初始约 `-500` 提升至 `200.0` 安全着陆基准线以上）、Clip 触发比例（Clip Fraction）及总损失。

  * 使用 `matplotlib` 绘制每回合奖励变化曲线，清晰展现在着陆场从坠毁到平稳着陆（两面旗之间）的收敛曲线。

## 三、 实验验收标准

1. **接口统一性**：所有 6 个实验的智能体均严格继承 `BaseAgent`，完整实现 `select_action(obs, training)` 与 `update(batch)` 方法。

2. **环境配置准确**：严格使用各章节指定的 Gymnasium 环境 ID 及连续动作参数（特别是第 5 章与第 6 章的 `LunarLander-v3` 均开启 `continuous=True` 并使用连续推力输出）。

3. **训练可观测性**：运行脚本时终端/Notebook 正常显示 `tqdm` 动态进度条，训练完成后自动导出包含每回合奖励的 `pandas` CSV 日志文件。

4. **实际运行效果可验证**：训练结束后能以 `training=False` 运行评估回合，输出评估平均奖励与回合步数统计，并支持通过环境渲染（`render_mode="human"` 或 `"rgb_array"`）观察训练所得策略在实际环境中的运行表现。

5. **图表完整性**：使用 `matplotlib` 生成并保存各章每回合奖励变化曲线图，图像要素齐全（标题、轴标签、图例、原始曲线与平滑均值曲线）。

## 四、 已完成实验实现与运行说明

> 代码位于 `codes/` 目录，依赖由上层 `pyproject.toml` 管理。以下命令均需先进入 `codes/`，再用 `uv run` 执行。

### 4.1 公共模块

```
codes/
├── core/
│   ├── base_agent.py       # BaseAgent 抽象基类
│   ├── trainer.py          # Trainer 基类 + EpisodeTrainer / StepTrainer
│   └── plotter.py          # 单算法奖励曲线与多算法对比图
└── experiments/
    ├── exp01_mc.py         # 第1章：蒙特卡洛控制
    ├── exp02_td.py         # 第2章：SARSA 与 Q-Learning
    ├── exp03_dqn.py        # 第3章：DQN (CartPole-v1)
    ├── exp04_reinforce.py  # 第4章：REINFORCE (CartPole-v1)
    ├── exp05_a2c.py        # 第5章：A2C (LunarLander-v3, continuous)
    └── exp06_ppo.py        # 第6章：PPO (LunarLander-v3, continuous)
```

* `BaseAgent`：统一 `select_action(obs, training=True)` 与 `update(batch)` 接口，`save/load` 为可选实现。
* `Trainer`（抽象基类）：负责逐回合日志、滑动平均、`tqdm` 进度条、CSV 导出与训练后评估。
* `EpisodeTrainer`：整回合采样，回合结束后调用一次 `update`，适用于 MC、REINFORCE 等回合制算法。
* `StepTrainer`：每交互一步立即调用 `update`，并向智能体传入 `obs/action/reward/next_obs/next_action/done`，适用于 SARSA、Q-Learning、DQN 等算法。
* `RolloutTrainer`：固定步数 rollout（可跨回合累积）后调用一次 `update`，并向智能体传入 `{"rollout": [(obs, action, reward, next_obs, done), ...]}`，适用于 PPO 等大批量复用算法。
* `plot_rewards()`：绘制单个算法的原始奖励（半透明）与滑动平均奖励，可选传入 `reference` 绘制求解参考线。
* `plot_comparison()`：在同一画布对比多个算法的原始奖励与滑动平均奖励。
* `plot_frames()`：将若干环境画面拼接为一张关键帧图，供无头环境留存渲染演示。

### 4.2 第 1 章：蒙特卡洛方法（MC Control）

* **实现文件**：`experiments/exp01_mc.py`
* **环境**：`gym.make("Blackjack-v1", sab=True)`，动作 `0=停牌 Stick`、`1=要牌 Hit`。
* **算法**：首次访问蒙特卡洛控制（First-Visit MC Control）+ ε-贪心。
* **Q 表与计数**：`dict[state] -> np.ndarray(2)`，同步维护 `N(s,a)`，按 `Q(s,a) += (G - Q(s,a)) / N(s,a)` 做增量样本均值更新。
* **回报计算**：接收完整轨迹 `[(s_t, a_t, r_{t+1})]`，从后向前计算 `G_t = r_{t+1} + γG_{t+1}`。
* **默认参数**：`γ=1.0`，`ε: 0.3 → 0.02`（每回合乘 `0.99997`），首次访问更新，训练 100,000 回合，评估 1,000 回合。

```bash
cd /Users/john/git/course/RL/codes

# 默认训练 100,000 回合 + 评估 + 绘图
uv run python experiments/exp01_mc.py

# 自定义回合数与评估回合数
uv run python experiments/exp01_mc.py --episodes 200000 --eval-episodes 2000

# 训练后运行逐状态文本演示（Blackjack 无图形渲染）
uv run python experiments/exp01_mc.py --render
```

* **输出文件**：
  * `logs/exp01_mc_blackjack_train.csv`：`episode, reward, moving_avg_reward, episode_len, epsilon, q_states`
  * `logs/exp01_mc_blackjack_eval.csv`：`eval_episode, eval_reward, eval_len`
  * `logs/exp01_mc_blackjack_reward.png`：每回合奖励与 1000 回合滑动平均曲线
* **实测结果**（`seed=0`，100,000 回合）：训练末 1000 回合平均奖励 `-0.0570`；评估平均奖励 `-0.0560`、标准差 `0.9559`、平均回合步数 `1.42`。

### 4.3 第 2 章：时序差分学习（SARSA 与 Q-Learning）

* **实现文件**：`experiments/exp02_td.py`
* **环境**：`gym.make("CliffWalking-v1")`，`Discrete(48)` 状态、`Discrete(4)` 动作（上/右/下/左）。踩入悬崖返回起点并罚 `-100`（不终止），到达终点才终止。
* **共享表格**：`TabularAgent` 维护 `Q ∈ R^{48×4}` 与 ε-贪心动作选择；`SARSAAgent`、`QLearningAgent` 仅实现各自的自举目标。
* **SARSA（同策略）**：`Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]`，其中 `a'` 由行为策略实际选出并用于下一步交互。
* **Q-Learning（异策略）**：`Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]`。
* **默认参数**：`α=0.5`、`γ=1.0`、`ε=0.1`（恒定），每个算法训练 1,000 回合，评估 20 回合；因环境无内置回合上限，`max_steps=200`。

```bash
cd /Users/john/git/course/RL/codes

# 训练两种算法 + 同画布对比 + 评估 + 路径输出
uv run python experiments/exp02_td.py

# 附加 ANSI 文本网格演示（无头/服务器环境安全）
uv run python experiments/exp02_td.py --render-mode ansi

# 本地桌面动态渲染演示（创建 human 窗口，失败时回退 ANSI）
uv run python experiments/exp02_td.py --render-mode human

# 自定义回合数
uv run python experiments/exp02_td.py --episodes 2000 --eval-episodes 50
```

* **输出文件**：
  * `logs/exp02_sarsa_cliffwalking_train.csv`
  * `logs/exp02_qlearning_cliffwalking_train.csv`
  * `logs/exp02_sarsa_cliffwalking_eval.csv`
  * `logs/exp02_qlearning_cliffwalking_eval.csv`
  * `logs/exp02_td_cliffwalking_comparison.png`：SARSA 与 Q-Learning 的原始奖励及 50 回合滑动平均对比
* **实测结果**（`seed=0`，1000 回合）：

| 算法 | 训练末 50 回合均值 | 评估均值 | 评估平均步数 | 贪心路径 |
| --- | --- | --- | --- | --- |
| SARSA | `-20.22` | `-17.00` | 17 | 绕行上方安全路径 |
| Q-Learning | `-33.52` | `-13.00` | 13 | 紧贴悬崖的最短路径 |

训练期 Q-Learning 因 ε-探索频繁跌入悬崖，平均奖励低于 SARSA；评估期关闭探索后，Q-Learning 走出 13 步最短路径，SARSA 则选择 17 步安全绕行路径。

### 4.4 第 3 章：深度 Q 网络（DQN）

* **实现文件**：`experiments/exp03_dqn.py`
* **环境**：`gym.make("CartPole-v1")`，4 维连续观测、`Discrete(2)` 动作（左推/右推），单回合上限 500 步。
* **网络结构**：`QNetwork` 为 `4 → 128 → 128 → 2` 的 ReLU MLP；`policy_net` 在线更新，`target_net` 定期从 `policy_net` 同步。
* **经验回放**：`ReplayBuffer` 以 NumPy 循环数组维护固定容量 `10,000` 的 `(s, a, r, s', done)` 转移，按均匀随机采样 mini-batch。
* **动作选择**：训练时 ε-贪心，ε 随交互步数从 `1.0` 线性衰减至 `0.1`（`8,000` 步）；评估时执行纯贪心 `argmax_a Q_θ(s,a)`。
* **参数更新**：从回放池采样 `batch_size=64`，TD 目标为 `y = r + γ(1-done) max_a' Q_{θ^-}(s',a')`，使用 Smooth L1 Loss + Adam 更新 `policy_net`，每 `100` 次梯度更新同步一次 `target_net`。
* **默认参数**：`γ=0.99`、`lr=5e-4`、`buffer_size=10,000`、`learning_starts=500`、`target_update=100`，训练 500 回合，评估 20 回合。
* **消融开关**：`--ablation` 会额外训练一组 `use_target_network=False` 的变体，并与完整 DQN 绘制奖励对比曲线。

```bash
cd /Users/john/git/course/RL/codes

# 默认训练 500 回合 + 评估 + 奖励曲线（含 475 求解参考线）+ 保存模型
uv run python experiments/exp03_dqn.py

# 附加“去除目标网络”消融对比
uv run python experiments/exp03_dqn.py --ablation

# 无头环境下采集关键帧拼图（logs/exp03_dqn_cartpole_demo.png）
uv run python experiments/exp03_dqn.py --render-mode rgb

# 本地桌面动态渲染（失败时自动退回关键帧拼图）
uv run python experiments/exp03_dqn.py --render-mode human

# 自定义回合数与评估回合数
uv run python experiments/exp03_dqn.py --episodes 1000 --eval-episodes 50
```

* **输出文件**：
  * `logs/exp03_dqn_cartpole_train.csv`：`episode, reward, moving_avg_reward, episode_len, epsilon, buffer_size, td_loss, q_mean`
  * `logs/exp03_dqn_cartpole_eval.csv`：`eval_episode, eval_reward, eval_len`
  * `logs/exp03_dqn_cartpole_reward.png`：每回合奖励、50 回合滑动平均与 `475.0` 参考线
  * `logs/exp03_dqn_cartpole.pt`：`policy_net` / `target_net` / 优化器权重
  * `logs/exp03_dqn_cartpole_demo.png`：评估回放关键帧拼图
  * `--ablation` 额外生成 `logs/exp03_dqn_cartpole_no_target_{train,eval}.csv` 与 `logs/exp03_dqn_cartpole_ablation.png`
* **实测结果**（`seed=0`，500 回合）：训练末 50 回合平均奖励 `482.66`；评估平均奖励 `500.00`、标准差 `0.0000`、平均回合步数 `500.00`，策略可稳定保持倒立至时间上限。
* **消融结果**（`seed=0`，500 回合，去除目标网络）：训练末 50 回合平均奖励 `10.22`，评估平均奖励 `9.35`、标准差 `0.7452`；`td_loss` 与 `q_mean` 持续发散至 `10^5~10^6` 量级，验证目标网络对稳定自举目标的关键作用。
* **说明**：DQN 在 CartPole 上对随机种子与超参数较敏感，个别种子可能停留在局部最优；如需复现表格结果请保持 `--seed 0`，并可通过调整 `--seed` 观察不同初始化下的收敛差异。

#### 超参数调优经验（CartPole DQN 稳定性）

初版配置（`lr=1e-3`、`γ=0.99`、`target_update=500`、`ε: 1.0→0.05/10,000`、`buffer=10,000`、`batch=64`、500 回合）在 `seed=0` 下训练末 50 回合仅 `104.94`，评估 `130.95 ± 16.63`，未达到 `475` 求解线。逐项定位后得到下表参数，核心问题是**学习率、目标网络同步频率与探索衰减速度三者不匹配**，而非网络容量不足。

| 参数 / 机制 | 初版或尝试值 | 最终值 | 调整依据与实测现象 |
| --- | --- | --- | --- |
| `lr` | `1e-3` / `2e-3` | `5e-4` | `lr≥1e-3` 时多次出现评估回合骤降到 `9~20` 步的崩溃；降到 `5e-4` 后 `seed=0` 可稳定跑满 500 步 |
| `target_update` | `500` / `200` / `50` / `10` | `100` | 与高 `lr` 组合时，频繁同步（`10~50`）会造成 Q 值剧烈震荡并最终塌缩；`500` 又学习过慢；`100` 在该环境最平衡 |
| `epsilon_end` / 衰减步数 | `0.05` / `10,000`，`0.01` / `5,000` | `0.1` / `8,000` | 探索过早降到 `0.01` 会提前锁定次优策略；保留约 10% 探索后训练更稳、评估更高 |
| 网络结构 | 1×128 / 2×128 | `2×128` | 单隐藏层在部分配置下反而更易塌缩；`2×128` 配合 `lr=5e-4` 可稳定收敛 |
| 梯度裁剪 | `clip_grad_norm_=10` | 不启用 | 对部分种子有帮助，但 `seed=0` 从评估 500 跌到 `97.3`，整体不稳定，故移除 |
| 截断自举 | 仅 `terminated` 停止自举 | 按 `done`（含 `truncated`） | 理论上截断时继续 bootstrap 更正确，但实测 `seed=0/2` 明显变差；最终与指南公式保持一致 |
| 训练回合数 | `500` / `1000` | `500` | 1000 回合且持续 ε 探索会出现后期漂移：`seed=0` 评估从 500 降到 `184.7`；500 回合已足够 |
| `batch_size` / `buffer_size` / `learning_starts` | `64` / `10,000` / `500` | 不变 | 该组合未观察到明显瓶颈，保持默认以控制变量 |

* **典型失败对照**（`seed=0`）：
  * 初版：训练末 50 回合 `104.94`，评估 `130.95 ± 16.63`；
  * `target_update=50, lr=2e-3, γ=0.98`：训练末 50 回合 `187.72`，但贪心评估仅 `23.35`，出现明显的“训练奖励高、评估策略差”；
  * `target_update=10, lr=2e-3, γ=0.98, ε=0.01`：训练与评估均跌到 `9.4` 左右，策略完全塌缩；
  * 最终配置：训练末 50 回合 `482.66`，评估 `500.00 ± 0.00`。

* **通用教训**：
  1. 先稳定数值与更新节奏（`lr`、`target_update`、`ε` 衰减），再增加训练回合数；高 `lr` 配合频繁目标同步是本次崩溃的主因。
  2. 训练奖励高不等于策略好：必须用 `training=False` 的贪心评估交叉验证，本次曾出现训练 `187.72`、评估 `23.35` 的明显背离。
  3. CartPole DQN 对随机种子高度敏感：最终配置在 `seed=0/2/3` 可达到 500，但 `seed=1/4` 仍可能停在 `120~140`；复现表格结果应固定 `--seed 0`，评估算法稳定性时建议至少跑 3~5 个种子并报告均值与方差。
  4. 去除目标网络的消融会迅速发散（评估 `9.35`，`td_loss/q_mean` 到 `10^5~10^6`），说明在函数逼近下稳定的自举目标比单纯的网络结构更关键。

### 4.5 第 4 章：策略梯度（REINFORCE）

* **实现文件**：`experiments/exp04_reinforce.py`
* **环境**：`gym.make("CartPole-v1")`，4 维连续观测、`Discrete(2)` 动作，单回合上限 500 步。
* **算法**：蒙特卡洛策略梯度（REINFORCE）+ 折扣回报标准化（Baseline 降方差）。
* **网络结构**：`PolicyNetwork` 为 `4 → 128 → 128 → 2` 的 ReLU MLP，输出动作 logits，经 `Categorical` 构造动作分布。
* **动作选择**：训练时从分布中采样，并把该步 `log π(a|s)`（保留计算图）与熵缓存到智能体内部；评估时取 `argmax` 确定性动作。
* **回报与更新**：`EpisodeTrainer` 在整回合结束后传入轨迹 `[(s_t, a_t, r_{t+1})]`，倒序计算 `G_t = r_{t+1} + γ G_{t+1}`，按 `Ĝ_t = (G_t - μ_G)/(σ_G + 1e-8)` 标准化后最小化 `L = -mean(log π(a_t|s_t) · Ĝ_t)`，更新完成即清空缓存。
* **默认参数**：`γ=0.99`、`lr=1e-2`、`hidden_dim=128`，训练 800 回合，评估 20 回合。
* **消融开关**：`--ablation` 会额外训练一组 `normalize_returns=False` 的变体，并与完整 REINFORCE 绘制奖励对比曲线。

```bash
cd /Users/john/git/course/RL/codes

# 默认训练 800 回合 + 评估 + 奖励曲线（含 475 求解参考线）+ 保存模型
uv run python experiments/exp04_reinforce.py

# 附加“不做回报标准化”消融对比
uv run python experiments/exp04_reinforce.py --ablation

# 无头环境下采集关键帧拼图（logs/exp04_reinforce_cartpole_demo.png）
uv run python experiments/exp04_reinforce.py --render-mode rgb

# 本地桌面动态渲染（失败时自动退回关键帧拼图）
uv run python experiments/exp04_reinforce.py --render-mode human

# 自定义回合数与评估回合数
uv run python experiments/exp04_reinforce.py --episodes 1200 --eval-episodes 50
```

* **输出文件**：
  * `logs/exp04_reinforce_cartpole_train.csv`：`episode, reward, moving_avg_reward, episode_len, policy_loss, entropy`
  * `logs/exp04_reinforce_cartpole_eval.csv`：`eval_episode, eval_reward, eval_len`
  * `logs/exp04_reinforce_cartpole_reward.png`：每回合奖励、50 回合滑动平均与 `475.0` 参考线
  * `logs/exp04_reinforce_cartpole.pt`：`policy_net` / 优化器权重
  * `logs/exp04_reinforce_cartpole_demo.png`：评估回放关键帧拼图
  * `--ablation` 额外生成 `logs/exp04_reinforce_cartpole_no_norm_{train,eval}.csv` 与 `logs/exp04_reinforce_cartpole_ablation.png`
* **实测结果**（`seed=0`，800 回合）：训练末 50 回合平均奖励 `500.00`；评估平均奖励 `500.00`、标准差 `0.0000`、平均回合步数 `500.00`，单回合演示同样跑满 500 步。约 180 回合（183）滑动平均首次触及 500，第 542 回合左右出现一次高方差回落（滑动平均降至 `378.40`）后恢复满分，直观体现策略梯度的方差特性。
* **消融结果**（`seed=0`，800 回合，不做回报标准化）：训练末 50 回合平均奖励 `27.62`，评估平均奖励 `28.05`、标准差 `3.8041`；奖励曲线在 180 回合附近冲高至约 `400` 后迅速崩塌并长期停留在 `20～120`，验证回报标准化（Baseline 降方差）对 REINFORCE 稳定收敛的关键作用。

#### 稳定性对照：回报标准化（Baseline 降方差）

本实验未做超参数扫描：`γ=0.99`、`lr=1e-2`、`hidden_dim=128`、`episodes=800` 均为首次采用的默认值，一次即收敛到评估满分。因此这里只记录唯一有真实对照的变量——是否对折扣回报做标准化：

| 配置 | 训练末 50 回合 | 评估均值 | 评估标准差 | 曲线特征 |
| --- | --- | --- | --- | --- |
| 标准化（默认，`normalize_returns=True`） | `500.00` | `500.00` | `0.0000` | 183 回合滑动均值触及 500，第 542 回合回落到 `378.40` 后恢复 |
| 不标准化（`--ablation`） | `27.62` | `28.05` | `3.8041` | 第 172 回合滑动均值冲高至 `407.82` 后崩塌，长期停在 `20～120` |

* **解释**：CartPole 单回合回报最高 500，若不标准化，`log π(a|s)·G_t` 的梯度量级与回报绝对值成正比，在 `lr=1e-2` 下单次更新就能把策略推离已学到的好行为；标准化后 `Ĝ_t` 均值 0、方差 1，使更新步长与回报尺度解耦，相当于用批次均值作 baseline。
* **复现命令**：`uv run python experiments/exp04_reinforce.py --ablation`，产物为 `logs/exp04_reinforce_cartpole_no_norm_{train,eval}.csv` 与 `logs/exp04_reinforce_cartpole_ablation.png`。
* **注意**：消融组在第 172 回合也曾冲高到 `407.82`，说明 REINFORCE 本身能短暂学到有效策略，崩塌发生在后续更新；因此不能只看峰值，需看训练末滑动平均与贪心评估结果。

### 4.6 第 5 章：优势演员-评论家（A2C）

* **实现文件**：`experiments/exp05_a2c.py`
* **环境**：`gym.make("LunarLander-v3", continuous=True)`，8 维连续观测、2 维连续动作 `Box(-1, 1, (2,))`（主引擎/侧向引擎推力），单回合上限 1000 步。
* **网络结构**：双独立网络——`Actor` 为 `8 → 128 → 128` 共享特征 + `mu_head`（输出经 `tanh` 限幅到 `(-1, 1)`）+ 可学习 `log_std` 参数（`σ ∈ [0.22, 1.65]`），构建 `Normal(mu, std)`；`Critic` 为 `8 → 128 → 128 → 1` 输出标量 `V(s)`。
* **动作选择**：训练时从 `Normal(mu, std)` 采样并 `clamp(-1, 1)`；评估时直接输出确定性均值动作。
* **n-step 优势更新**：智能体内部 n-step 缓冲（`n=32`），攒满 n 步或回合结束时 flush 一次，按 `G_t = Σγ^k r_{t+k} + γ^n V(s_{t+n})` 计算回报，优势 `A_t = G_t - V(s_t)` 并做标准化，损失为 `actor_loss + 0.5·critic_loss - 0.01·entropy`，梯度裁剪 `0.5`。
* **稳定性处理**（实测调优得出，均已在注释中说明）：内部奖励乘 `0.01` 缩放以匹配网络输出尺度；`tanh` 限制策略均值、`log_std` 限制在 `[-1.5, 0.5]`，避免 μ 发散/σ 塌缩导致 `log_prob` 数值爆炸。
* **默认参数**：`γ=0.99`、`lr=7e-4`、`n_step=32`、`entropy_coef=0.01`、`critic_coef=0.5`、`reward_scale=0.01`，训练 6000 回合，评估 20 回合。

```bash
cd /Users/john/git/course/RL/codes

# 默认训练 6000 回合 + 评估 + 奖励曲线（含 200 安全着陆参考线）+ 保存模型
uv run python experiments/exp05_a2c.py

# 无头环境下采集关键帧拼图（logs/exp05_a2c_lunarlander_demo.png）
uv run python experiments/exp05_a2c.py --render-mode rgb

# 本地桌面动态渲染（失败时自动退回关键帧拼图）
uv run python experiments/exp05_a2c.py --render-mode human

# 自定义回合数与评估回合数
uv run python experiments/exp05_a2c.py --episodes 8000 --eval-episodes 50
```

* **输出文件**：
  * `logs/exp05_a2c_lunarlander_train.csv`：`episode, reward, moving_avg_reward, episode_len, actor_loss, critic_loss, entropy`
  * `logs/exp05_a2c_lunarlander_eval.csv`：`eval_episode, eval_reward, eval_len`
  * `logs/exp05_a2c_lunarlander_reward.png`：每回合奖励、50 回合滑动平均与 `200.0` 安全着陆参考线
  * `logs/exp05_a2c_lunarlander.pt`：`actor` / `critic` / 优化器权重
  * `logs/exp05_a2c_lunarlander_demo.png`：评估回放关键帧拼图
* **实测结果**（`seed=0`，6000 回合，单环境 CPU 约 4 分钟）：训练末 50 回合平均奖励 `189.10`，末 200 回合均值 `202.42`；评估平均奖励 `231.81`、标准差 `70.48`、平均回合步数 `255.45`（由初始约 `-1000` 提升至 `-200` 以内并突破 `200` 安全着陆线）。`--render-mode rgb` 演示回合得分 `247`、用 `175` 步在两面旗之间平稳着陆。
* **说明**：单环境 A2C 方差较大，训练曲线在 0～200 区间明显振荡，约 4000 回合后才稳定越过 `200` 参考线；若需更快收敛可增大 `n_step` 或缩短每回合步数上限。

#### 超参数调优经验（A2C 稳定性修复）

A2C 初版直接沿用常见教学参数（`n_step=5`、`lr=3e-4`、不缩放奖励、`log_std ∈ [-20, 2]`、策略均值无约束），在 LunarLander 上训练 1500 回合完全学不动且数值发散。逐项定位后共修正 7 项参数/机制（下表另附 1 项确认保留的 `gamma`）：

| 参数 / 机制 | 初值 | 终值 | 调整依据与实测现象 |
| --- | --- | --- | --- |
| `log_std` 边界 | `[-20, 2]` | `[-1.5, 0.5]`（`σ ∈ [0.22, 1.65]`） | σ 无下界时会被优化器持续推向 0（`entropy` 从 1.84 跌到 `-9.68`），与 μ 漂移叠加后 `log_prob` 峰值爆到 1e11 量级，`actor_loss` 从 `-5` 涨到 `-4e20`；收紧边界后数值稳定 |
| 策略均值 | 线性输出 | `tanh` 限幅到 `(-1, 1)` | 仅限制 σ 还不够：`mu` 会持续漂到 1e5 量级，而动作被环境 `clip` 到 ±1，`log_prob` 与实际动作严重不匹配，`actor_loss` 仍会到 1e11。加 `tanh` 后梯度才回到正常量级（`O(0.01)`） |
| `reward_scale` | `1.0` | `0.01` | LunarLander 单回合回报在 `-1000` 量级，策略梯度与 critic 回归梯度同步放大，一次更新就能把网络推崩；缩放后价值目标约 `-10`，`critic_loss` 稳定在 `0.001～0.5` |
| 优势标准化 | 无 | 每批 `(A - mean) / std` | n-step 回报方差大且与奖励尺度绑定，标准化后 actor 更新步长与 batch 大小、奖励尺度解耦 |
| `n_step` | `5` | `16` → `32` | 5 步时每次只用 5 条样本，梯度噪声极大；32 步既保留 n-step 的低偏差，又能提供足够 batch（约 1/6 回合），是越过“悬停不开引擎”局部最优的关键 |
| `lr` | `3e-4` | `7e-4` | 单环境小批量需要更快的参数更新；配合 `grad_norm=0.5` 裁剪后不再爆梯度 |
| `episodes` | `1500` | `6000` | 3000 回合评估仍只有 `-12.77`，训练曲线在 `0～200` 区间长期振荡，约 4000 回合后才稳定越过 `200`；6000 回合才得到末 200 回合均值 `202.42` |
| `gamma` | `0.99` | `0.99`（保留） | LunarLander 单回合数百步，需长视界才能把着陆奖励传回早段，与 PPO 章节一致 |

* **失败 → 修复的实测对照**（`seed=0`，均为当时修改后的完整重跑）：

| 配置 | 训练末 50 回合 | 评估均值 | 关键现象 |
| --- | --- | --- | --- |
| 初版（`n=5`、`lr=3e-4`、无缩放、`σ ∈ [e⁻²⁰, e²]`、μ 无约束） | `-1194.23` | `-1194.07 ± 419.07` | `actor_loss → -4e20`，`entropy → -9.68`，完全发散 |
| + `reward_scale=0.01` + `σ ∈ [0.0067, 2.7]` + 优势标准化 + `n=16` | `-301.63` | `-384.40 ± 65.03` | 数值暂时可控，但 1000 回合后 `actor_loss → -2e6`，σ 再次塌缩 |
| + `σ ∈ [0.22, 1.65]` + `lr=7e-4` | `-577.57` | `-581.89 ± 153.30` | 更差：σ 被钉在下界，`actor_loss → -5e11`（μ 无约束的隐性爆炸） |
| + 策略均值 `tanh` 限幅 | `-217.94` | `-165.20 ± 36.64` | 数值彻底稳定，但停在“悬停不坠毁”（评估 `len≈948`），得分卡在 -200 附近 |
| + `n=32` + 3000 回合 | `-75.40` | `-12.77 ± 121.54` | 开始出现稳定着陆，但评估方差仍大 |
| + 6000 回合（最终配置） | `189.10` | `231.81 ± 70.48` | 末 200 回合均值 `202.42`，稳定越过 `200` |

* **通用教训**：连续高斯策略的两个数值危险源是 `σ → 0` 与 `μ` 无界，二者都会让 `log_prob` 爆炸；先给两者加硬边界，再调奖励尺度与批量大小，比一开始就扫 `lr` 有效得多。

### 4.7 第 6 章：近端策略优化（PPO）

* **实现文件**：`experiments/exp06_ppo.py`
* **环境**：`gym.make("LunarLander-v3", continuous=True)`，8 维连续观测、2 维连续动作 `Box(-1, 1, (2,))`（主引擎/侧向引擎推力），单回合上限 1000 步。
* **网络结构**：`ActorCritic` 共享特征层 `8 → 64 → 64`（Tanh），Actor 头输出 `μ = tanh(·)`（限幅到 `[-1, 1]`）与可学习 `log_std`（`σ ∈ [0.22, 1.65]`），Critic 头输出标量 `V(s)`。
* **动作选择**：训练时从 `Normal(μ, σ)` 采样并 `clamp(-1, 1)`；评估时直接输出均值动作。
* **更新流程**：`RolloutTrainer` 固定采集 `2000` 步（可跨回合累积，约 2～5 个回合）后调用一次 `update`：
  1. 当前参数即旧策略，前向得到 `log_prob_old` 与 `V(s)`；
  2. GAE 计算优势 `Â_t` 与目标价值 `R_t = Â_t + V(s_t)`，并标准化优势；
  3. 对同一批数据做 `K=10` 个 epoch 的 `minibatch=64` 复用，目标为 `L_CLIP + 0.5·MSE(V, R) − 0.01·熵`，梯度裁剪 `0.5`，并统计 Clip Fraction。
* **默认参数**：`γ=0.99`、`λ=0.95`、`lr=3e-4`、`clip=0.2`、`reward_scale=0.1`，训练 1000 回合，评估 20 回合。

```bash
cd /Users/john/git/course/RL/codes

# 默认训练 1000 回合 + 评估 + 奖励曲线（含 200 安全着陆参考线）+ 保存模型
uv run python experiments/exp06_ppo.py

# 无头环境下采集关键帧拼图（logs/exp06_ppo_lunarlander_demo.png）
uv run python experiments/exp06_ppo.py --render-mode rgb

# 本地桌面动态渲染（失败时自动退回关键帧拼图）
uv run python experiments/exp06_ppo.py --render-mode human

# 自定义回合数与 rollout 长度
uv run python experiments/exp06_ppo.py --episodes 2000 --rollout-steps 4000
```

* **输出文件**：
  * `logs/exp06_ppo_lunarlander_train.csv`：`episode, reward, moving_avg_reward, episode_len, actor_loss, critic_loss, entropy, clip_fraction`（首个 rollout 完成前的若干回合指标为 `NaN`）
  * `logs/exp06_ppo_lunarlander_eval.csv`：`eval_episode, eval_reward, eval_len`
  * `logs/exp06_ppo_lunarlander_reward.png`：每回合奖励、50 回合滑动平均与 `200.0` 安全着陆参考线
  * `logs/exp06_ppo_lunarlander.pt`：`net` / 优化器权重
  * `logs/exp06_ppo_lunarlander_demo.png`：评估回放关键帧拼图
* **实测结果**（`seed=0`，1000 回合，`rollout_steps=2000`，共 283 次 PPO 更新，CPU 约 1 分 30 秒）：首回合 `-469.95`，训练末 50 回合平均奖励 `223.59`，末 200 回合均值 `228.08`；评估平均奖励 `248.97`、标准差 `61.42`、平均回合步数 `332.75`；`--render-mode rgb` 演示得分 `214`，用 `354` 步在两面旗之间平稳着陆。
* **说明**：LunarLander 单回合奖励在 `[-1000, 300]` 量级，内部乘 `0.1` 缩放后再学习，日志与图表仍为环境原始奖励；曲线从约 `-470` 持续上升，约 750 回合越过 `200` 参考线并稳定在其上方，相比第 5 章 A2C（需 6000 回合）收敛明显更快。

#### 超参数调优经验（Pendulum → LunarLander）

从 `Pendulum-v1` 切到 `LunarLander-v3 (continuous=True)` 时，PPO 主体（GAE、比率裁剪、`K=10` epochs、`minibatch=64`）无需改动，但下面 6 个与环境相关的超参数必须重调，否则会直接学不动或行为不一致：

| 参数 | 原值（Pendulum） | 新值 | 调整依据 |
| --- | --- | --- | --- |
| `action_limit` | `2.0` | `1.0` | LunarLander 动作空间是 `Box(-1, 1, (2,))`。若沿用 ±2，`tanh` 均值仍在 ±1 内，但采样动作被 `clamp(±2)` 送去环境后又被环境截断到 ±1，`log_prob` 与实际执行动作不一致，策略会持续偏向边界 |
| `gamma` | `0.9` | `0.99` | LunarLander 单回合 `100～1000` 步，`0.9` 的有效视界约 10 步，`+100` 的着陆奖励传不回早抬升阶段；`0.99` 视界约 100 步，奖励信号才能传导到“下降→悬停→着陆”整段轨迹 |
| `reward_scale` | `0.1` | `0.1`（保留） | 原始回报 `-1000～+300`，乘 `0.1` 后价值目标在 `-100～30`，与 `64×64` 网络的输出尺度匹配；实测 `critic_loss` 稳定在 `0.03～10`，未出现价值发散 |
| `rollout_steps` | `2000` | `2000`（保留） | LunarLander 每回合 `100～1000` 步，2000 步约为 2～5 个回合；1000 回合共触发 283 次更新，兼顾 on-policy 时效性与多 epoch 复用的批量收益 |
| `max_steps` | `200` | `1000` | 必须与环境 `TimeLimit` 对齐；若仍为 200，评估回合会在中局被 trainer 提前截断，指标偏低 |
| `episodes` | `4000` | `1000` | 实测 300 回合评估已达 `121.74`、1000 回合达 `248.97`，继续训练收益递减；降至 1000 后 CPU 训练只需约 1.5 分钟 |

* **验证数据**（`seed=0`，`rollout_steps=2000`）：300 回合时训练末 50 回合均值 `68.92`、评估 `121.74`（5 回合，标准差 `141.25`）；1000 回合时分别为 `223.59` 与 `248.97`（20 回合，标准差 `61.42`）。标准差随训练明显下降，是判断策略从“偶发着陆”转为“稳定着陆”的直观信号。
* **图表参考线**：Pendulum 的 `-200` 是任务目标值，LunarLander 应改为 `+200`（官方“解决”阈值），否则图象会错误地把优秀策略标在参考线之下。
* **日志注意**：`RolloutTrainer` 按固定步数更新，LunarLander 回合长短不一，首个 rollout 完成前的若干回合 `actor_loss / critic_loss / entropy / clip_fraction` 为 `NaN`，属正常预热段，不影响绘图（只依赖 `reward` 列）。

### 4.8 统一评估规范

六个实验均遵循：

1. 使用独立测试种子（`eval_seed = seed + 1_000_000`）运行评估回合。
2. 评估时调用 `select_action(obs, training=False)`，不更新模型。
3. 用 `tqdm` 展示评估进度，用 `pandas` 保存评估 CSV。
4. 打印评估平均奖励、奖励标准差、平均回合步数，并与训练末期滑动平均奖励对照。
