# 从零实现 LLM 对齐算法：DPO / PPO / GRPO

只用 **PyTorch + transformers**（LoRA 用 peft，数据读取用 datasets）手写三种主流的大模型强化学习后训练算法，不依赖 TRL。
基座模型为 Qwen2.5-0.5B，代码按 Mac（MPS）单机可跑的规模设置默认参数，适合教学和理解算法细节。

---

## 目录

1. [算法原理概述](#1-算法原理概述)
2. [强化学习后训练 LLM 简介](#2-强化学习后训练-llm-简介)
3. [项目实现](#3-项目实现)

---

## 1. 算法原理概述

### 1.1 共同的优化目标

三种算法都在优化同一个"带 KL 约束的奖励最大化"目标。记 prompt 为 $x$，回复为 $y$，当前策略为 $\pi_\theta$，参考策略（通常是 SFT 模型）为 $\pi_{\text{ref}}$，奖励为 $r(x,y)$：

$$
\max_{\pi_\theta}\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot|x)}\big[r(x,y)\big]\;-\;\beta\,\mathbb{D}_{\mathrm{KL}}\big[\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big]
$$

- 第一项：让模型生成得分更高的回复。
- 第二项：KL 惩罚，防止模型为了刷分而偏离 SFT 模型太远（语言崩坏、reward hacking）。$\beta$ 越大越保守。

三种算法的区别，本质上是**如何拿到奖励信号**以及**如何处理这个目标**：

| | DPO | PPO | GRPO |
|---|---|---|---|
| 数据 | 离线偏好对 $(x, y_w, y_l)$ | 在线采样 + 奖励函数 | 在线采样 + 奖励函数 |
| 是否需要奖励函数 | 不需要（隐式奖励） | 需要 | 需要 |
| 是否需要 critic | 否 | 是（价值网络） | 否 |
| KL 约束位置 | 隐含在损失中 | 逐 token 放进奖励 | 直接加在损失里 |
| 优势来源 | 无（直接做对比分类） | GAE | 组内奖励标准化 |
| 显存/复杂度 | 低 | 高 | 中 |

### 1.2 DPO（Direct Preference Optimization）

**核心思想：把 RLHF 的"训练奖励模型 + 强化学习"两步，压缩成一个监督式的分类损失。**

上面的目标有闭式最优解：

$$
\pi^*(y|x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\exp\!\big(r(x,y)/\beta\big)
$$

反解出奖励：

$$
r(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)}+\beta\log Z(x)
$$

人类偏好用 Bradley–Terry 模型描述：$P(y_w\succ y_l)=\sigma\big(r(x,y_w)-r(x,y_l)\big)$。代入后，配分函数 $Z(x)$ 在两项相减时抵消，得到只依赖策略本身的损失：

$$
\mathcal{L}_{\text{DPO}}=-\,\mathbb{E}\Big[\log\sigma\Big(\beta\big[\underbrace{\log\tfrac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)}}_{\text{chosen 隐式奖励}}-\underbrace{\log\tfrac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}}_{\text{rejected 隐式奖励}}\big]\Big)\Big]
$$

直观理解：**拉高 chosen 相对参考模型的概率，压低 rejected 相对参考模型的概率**，参考模型提供"锚点"，起到 KL 约束的作用。

训练时常看两个指标：
- `reward_acc`：chosen 隐式奖励高于 rejected 的比例（越接近 1 越好）。
- `margin`：两者隐式奖励之差的均值。

优点是简单稳定、不需要采样；缺点是只能利用已有的偏好数据（离线），无法根据模型自己当前的输出继续探索。

### 1.3 PPO（Proximal Policy Optimization）

**核心思想：在线采样，用 critic 估计优势，用"裁剪"限制每次更新幅度。**

把生成过程看成逐 token 的决策：状态 $s_t$ 是 prompt 加已生成的 token，动作 $a_t$ 是下一个 token。

**① 奖励构造。** 奖励函数只对整条回复给一个分数，因此：

$$
r_t=-\beta\big[\log\pi_\theta(a_t|s_t)-\log\pi_{\text{ref}}(a_t|s_t)\big],\qquad r_T\;\mathrel{+}=\;\text{score}(x,y)
$$

每个 token 都带一个 KL 惩罚，最后一个 token 额外加上奖励函数的分数。

**② GAE（广义优势估计）。** critic 估计状态价值 $V_\phi(s_t)$，然后：

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad A_t=\delta_t+\gamma\lambda A_{t+1}
$$

$\lambda$ 在偏差与方差之间折中：$\lambda=0$ 是单步 TD（低方差、高偏差），$\lambda=1$ 是蒙特卡洛（无偏、高方差）。回报目标为 $R_t=A_t+V(s_t)$。优势在批内做标准化以稳定训练。

**③ 裁剪的策略损失。** 记重要性比率 $\rho_t=\pi_\theta(a_t|s_t)/\pi_{\theta_{\text{old}}}(a_t|s_t)$：

$$
\mathcal{L}^{\text{clip}}=-\,\mathbb{E}_t\Big[\min\big(\rho_tA_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\big)\Big]
$$

当比率偏离 1 超过 $\epsilon$ 时梯度被截断，保证同一批数据多轮更新时策略不会走得太远。

**④ 价值损失。** $\mathcal{L}^V=\tfrac12\,\mathbb{E}_t\big[(V_\phi(s_t)-R_t)^2\big]$，总损失为 $\mathcal{L}=\mathcal{L}^{\text{clip}}+c_v\mathcal{L}^V$。

PPO 同时需要：策略、参考模型、奖励函数、价值网络，工程上最重，但最通用，奖励可以是任意形式。

### 1.4 GRPO（Group Relative Policy Optimization）

**核心思想：去掉 critic，用同一个 prompt 的一组回复互相当基线。**

对每个 prompt 采样 $G$ 条回复，得到奖励 $r_1,\dots,r_G$，组内标准化得到优势：

$$
A_i=\frac{r_i-\operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)+\varepsilon}
$$

同一条回复内所有 token 共享这个优势 $A_i$。KL 约束不再放进奖励，而是直接作为损失里的一项，使用 k3 估计（采样自 $\pi_\theta$ 时对 KL 的无偏、非负估计）：

$$
\mathrm{KL}_t=\exp(\ell^{\text{ref}}_t-\ell^{\theta}_t)-(\ell^{\text{ref}}_t-\ell^{\theta}_t)-1,\qquad \ell_t=\log\pi(a_t|s_t)
$$

$$
\mathcal{L}_{\text{GRPO}}=-\,\mathbb{E}\Big[\min\big(\rho_tA_i,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_i\big)-\beta\,\mathrm{KL}_t\Big]
$$

- 省掉了价值网络，显存和实现都更轻。
- 当一组里所有回复得分相同时，优势全为 0，这一组不提供策略梯度信号；因此适合奖励有区分度的任务（尤其是"对/错"的可验证奖励）。
- 损失聚合方式有两种：先对每条回复按 token 平均再对回复平均（原版 GRPO），或所有 token 一起平均（DAPO 风格，长回复权重更大）。

---

## 2. 强化学习后训练 LLM 简介

### 2.1 后训练在整个流程中的位置

```
预训练 (Pretrain)  →  监督微调 (SFT)  →  对齐 / 强化学习 (Alignment / RL)
学习语言与知识         学会遵循指令         让输出更符合偏好、更正确、更安全
```

- **预训练**：在海量文本上做下一个 token 预测，获得语言与世界知识。
- **SFT**：用"指令 → 标准回答"的数据做模仿学习，模型学会对话和遵循指令的格式。
- **强化学习后训练**：不再模仿固定答案，而是让模型自己生成，根据反馈信号优化。

### 2.2 为什么 SFT 之后还需要强化学习

1. **SFT 只会模仿，不知道"什么更差"。** 它只见过好答案，没有"这个答案比那个差"的对比信息，而偏好和质量天然是相对的。
2. **训练与推理的分布不一致。** SFT 时每一步都看到标准答案的前缀，推理时却要面对自己生成的前缀，误差会累积。
3. **很多目标难以写成逐 token 的标签。** 有用、无害、诚实、推理正确、格式规范，这些是针对整条回复的评价，天然是序列级的奖励信号，适合用强化学习直接优化。

### 2.3 一个 RL 后训练系统的组成

| 组件 | 作用 |
|---|---|
| 策略模型（Policy） | 被优化的模型，负责生成回复 |
| 参考模型（Reference） | 通常是 SFT 模型，冻结，用来计算 KL 约束，防止策略跑偏 |
| 奖励来源 | 奖励模型（用人类偏好训练）、规则函数、或可验证的判题器 |
| 价值模型（Critic） | PPO 特有，估计每个位置的期望回报，用来降低梯度方差 |

### 2.4 主流路线

- **RLHF（基于人类反馈）**：先用人类偏好数据训练奖励模型，再用 PPO 等算法优化策略。
- **直接偏好优化（DPO 及其变体）**：跳过奖励模型和在线采样，直接在偏好对上训练，成本最低。
- **RLVR（基于可验证奖励）**：奖励来自可自动判定的规则，例如数学题答案是否正确、代码是否通过测试。没有奖励模型，也就没有奖励模型被"钻空子"的问题；GRPO 因为不需要 critic、实现轻，常被用在这类推理任务的训练上。

### 2.5 常见问题

- **Reward hacking**：策略学会钻奖励函数的空子（例如一味拉长回复）而不是真正变好。对策：KL 约束、多维度奖励、监控回复长度等指标。
- **KL 失控或坍缩**：$\beta$ 太小模型漂移，太大学不动。训练时要同时监控奖励和 KL。
- **采样与更新不一致**：在线算法要求采样分布与被优化的策略分布一致，采样时的 top-k、重复惩罚、dropout 都会破坏这一点。
- **显存压力**：同时存在策略、参考模型、critic 和长序列的 logits。LoRA 加"关闭 adapter 得到参考模型"是常见的省显存做法。

---

## 3. 项目实现

### 3.1 文件结构

```
.
├── config.py          # 你自己的配置模块（模型 ID、各类保存目录、数据文件），本仓库不含
├── rl_common.py       # 公用模块：模型加载、数据、打包、logprob、采样、训练工具
├── rewards.py         # 奖励函数：规则奖励 / 奖励模型 / 可验证奖励
├── dpo_train.py       # DPO
├── ppo_train.py       # PPO（含价值头与 GAE）
└── grpo_train.py      # GRPO
```

### 3.2 环境与前置条件

- 依赖：`torch`、`transformers`、`peft`、`datasets`。
- 需要已经完成 SFT，并得到 SFT 的 LoRA 适配器，三个脚本都以"基座 + 合并后的 SFT"作为起点。
- `config.py` 需要提供：

| 名称 | 说明 |
|---|---|
| `MODEL_ID` | 基座模型，例如 Qwen2.5-0.5B |
| `SFT_ADAPTER_DIR` | SFT 适配器目录 |
| `DPO_ADAPTER_DIR` / `DPO_OUTPUT_DIR` | DPO 的保存目录 |
| `DPO_DATASET_FILE` | `opencsg/UltraFeedback-chinese` 对应的数据文件 |
| `ensure_dirs()` | 创建目录，并设置 `HF_HOME` / `HF_ENDPOINT` |
| `PPO_ADAPTER_DIR` / `GRPO_ADAPTER_DIR`（可选） | 缺省时保存在 DPO 目录的同级 |

### 3.3 运行

```bash
python dpo_train.py     # 离线偏好优化
python ppo_train.py     # 在线 PPO
python grpo_train.py    # 在线 GRPO
```

各脚本顶部的大写常量就是超参数，直接修改即可。训练结束后保存 LoRA 适配器（PPO 另存价值头 `v_head.pt`）。

### 3.4 整体设计

三个脚本共用同一套底层组件，只在"损失怎么算、数据从哪来"上不同：

```
                      ┌────────────────────────── rl_common.py ──────────────────────────┐
                      │ load_policy_with_lora   reference_mode   pack_sequences           │
                      │ get_token_logps  sequence_logps  masked_mean/whiten               │
                      │ generate_rollouts  build_optimizer  optimizer_step  MetricLogger  │
                      └──────────────────────────────────────────────────────────────────┘
                           ▲                      ▲                         ▲
                 dpo_train.py             ppo_train.py              grpo_train.py
              离线偏好对 → DPO 损失   采样 → 奖励 → GAE → PPO 更新   采样 → 奖励 → 组内优势 → GRPO 更新
                                                  ▲                         ▲
                                              rewards.py（统一接口 reward_fn）
```

**策略与参考模型共用一份权重。** 基座合并 SFT 适配器后，再挂一个新的 LoRA：

- 开启 adapter → 当前策略 $\pi_\theta$（可训练）。
- 关闭 adapter（`reference_mode`）→ 参考策略 $\pi_{\text{ref}}$，也就是合并后的 SFT 模型。

这样不用额外加载一份参考模型。

**统一的序列打包。** `pack_sequences` 把 `(prompt_ids, completion_ids)` 打包成 right padding 的张量，并产生 `loss_mask`（只有回复部分为 1）。DPO 把 chosen 与 rejected 拼成 $2B$ 条一次前向；PPO / GRPO 把采样得到的回复同样送进这个入口，算损失的代码因此可以复用。

### 3.5 公用模块 `rl_common.py`

| 函数 / 类 | 作用 |
|---|---|
| `load_tokenizer` | 加载分词器，补 pad token，默认右侧 padding |
| `load_policy_with_lora` | 基座 → 合并 SFT → 挂新 LoRA，返回模型 |
| `reference_mode` | 上下文管理器，关闭 LoRA 且不记录梯度 |
| `load_preference_dataset` / `load_prompts` | 读取偏好对（DPO）/ 只取 prompt（PPO、GRPO） |
| `build_prompt_completion_ids` | 文本 → token，回复末尾补 EOS，按长度截断 |
| `pack_sequences` | 打包为 `input_ids` / `attention_mask` / `loss_mask` |
| `get_token_logps` / `sequence_logps` | 逐 token / 整句的对数概率（用 `-cross_entropy` 计算，比 `log_softmax + gather` 省显存） |
| `masked_mean` / `masked_whiten` | 带掩码的均值与标准化 |
| `generate_rollouts` | 对每个 prompt 采样若干回复，返回去掉 padding 的 token、是否正常结束等信息 |
| `build_optimizer` / `optimizer_step` | AdamW + 线性衰减；梯度裁剪、更新、调度、清梯度 |
| `MetricLogger` | 累积指标并输出平均值 |
| `format_prompt` | prompt 格式化的统一入口，如果 SFT 用了 chat template，只需改这里 |

### 3.6 各算法的实现要点

#### DPO（`dpo_train.py`）

- `dpo_loss` 直接对应 1.2 节的公式；参考模型的 logprob 通过 `reference_mode` 得到。
- 梯度累积：batch size 为 1，累积 16 步；最后一组不足 16 条时，按实际组大小做平均。
- 日志包括 `loss`、`reward_acc`、`margin`、`chosen_r`、`rejected_r`。

#### PPO（`ppo_train.py`）

一轮迭代的流程：

```
rollout 采样 → reward_fn 打分 → 计算旧策略 / 参考策略 logprob 与旧价值
→ 逐 token 奖励（KL 惩罚 + 末 token 加分）→ GAE → 优势标准化
→ 多个 epoch × 小批量更新（裁剪策略损失 + 价值损失）
```

- `PolicyWithValueHead`：在 LoRA 骨干上加一个线性价值头，策略与 critic 共享骨干；价值头零初始化，避免初期噪声梯度灌入骨干，并使用更高的学习率。
- `compute_gae`：按 mask 处理序列终止，终止后的价值视为 0。
- 奖励加在每条回复的最后一个 token 上，位置用 `(mask * arange).argmax(-1)` 取得。
- 价值裁剪默认关闭（`VF_CLIP=None`），因为奖励尺度较大时过小的裁剪范围会让 critic 学得很慢。
- 日志包括 `score`、`kl_ref`、`approx_kl`、`clipfrac`、`pg_loss`、`vf_loss`、`resp_len`、`finished`。

#### GRPO（`grpo_train.py`）

- 每个 prompt 采样 `GROUP_SIZE` 条回复，`group_advantages` 在组内做标准化；同一 prompt 的回复在张量中相邻，所以可以直接 `view(-1, G)` 分组。
- `grpo_loss`：裁剪的策略项 + k3 KL 项，支持 `seq_mean` / `token_mean` 两种聚合方式。
- 不使用 critic；`INNER_EPOCHS=1` 时严格 on-policy，同一批 rollout 只更新一次。
- 日志包括 `reward`、`group_std`（组内奖励标准差，接近 0 说明这批数据几乎没有学习信号）、`kl`、`clipfrac` 等。

#### 奖励函数（`rewards.py`）

统一接口：`reward_fn(prompts, responses, finished) -> Tensor(N,)`。

| 实现 | 说明 |
|---|---|
| `rule_based_reward` | 玩具规则奖励：中文字符比例 + 长度适中 + 4-gram 不重复 + 是否正常结束。仅用于先跑通流程，建议替换 |
| `RewardModelScorer` | 加载一个序列分类模型作为奖励模型；不同奖励模型的输入格式不同，需按实际模型调整 |
| `math_answer_reward` | 可验证奖励示例：取回复中最后一个数字与标准答案比较，需要自带带标准答案的数据 |

通过 `rewards.REWARD_MODEL_ID` 切换：为 `None` 时用规则奖励，否则用奖励模型。

### 3.7 实现细节与注意事项

**logprob / value 的位置对齐。** 位置 $t$ 的 logits 预测的是 token $t+1$，所以逐 token 的 logprob 与 value 都取 `[:, :-1]`，对应的掩码取 `loss_mask[:, 1:]`。价值头读取的是位置 $t$ 的隐藏状态，对应"已看到前 $t$ 个 token、即将生成下一个 token"的状态价值。

**采样用 left padding，训练用 right padding。** 批量生成需要 left padding；生成结束后用 `attention_mask` 去掉 padding，并在第一个 EOS 处截断，再统一用 `pack_sequences` 重新打包，避免位置编码上的歧义。

**保证采样分布等于被优化的策略分布。** 采样时显式关闭 top-k（`top_k=0`）和重复惩罚，因为 Qwen 的 `generation_config` 可能带有这些默认值。PPO / GRPO 中 LoRA dropout 设为 0，使 rollout 时的 logprob 与更新时的 logprob 一致，首个小批量的重要性比率才严格为 1。

**参考模型零额外开销。** 通过 `model.disable_adapter()` 得到，不增加参数副本，只增加一次前向。

**显存。** 词表约 15 万，logits 是主要开销。代码用 `-cross_entropy` 计算逐 token logprob，并在不需要时及时删除 logits；仍然不够时，可以减小 `MICRO_BATCH`、`MAX_NEW_TOKENS` 或 `MAX_PROMPT_LEN`。

### 3.8 默认超参数（面向 Mac 单机）

| | DPO | PPO | GRPO |
|---|---|---|---|
| 数据规模 | 200 个偏好对 | 256 个 prompt | 128 个 prompt |
| 每步样本 | batch 1，累积 16 | rollout 8，小批量 4，2 个 epoch | 2 个 prompt × 4 条回复 |
| 学习率 | 1e-5 | LoRA 1e-5，价值头 1e-4 | 1e-5 |
| 关键系数 | β = 0.1 | KL 系数 0.05，clip 0.2，λ = 0.95 | KL 系数 0.04，clip 0.2 |
| 最大回复长度 | 512 总长度 | 128 新 token | 128 新 token |

这些数值为了能在笔记本上跑通而压得很小，奖励曲线会比较抖；想看清趋势，需要增加迭代次数或每批样本数。

### 3.9 训练时建议关注的指标

| 指标 | 含义与判断 |
|---|---|
| DPO `reward_acc`、`margin` | 应随训练上升 |
| PPO / GRPO `reward` / `score` | 整体趋势应上升；同时看回复长度，防止靠变长刷分 |
| `kl` / `kl_ref` | 相对参考模型的漂移程度；增长过快说明 KL 系数偏小或学习率偏大 |
| PPO `approx_kl`、`clipfrac` | 单次更新幅度；`clipfrac` 长期很高说明步子太大 |
| GRPO `group_std` | 接近 0 说明同组回复得分几乎一样，优势全为零，可增大采样温度或组大小 |
| `finished` | 以 EOS 正常结束的回复比例；过低说明回复经常被长度上限截断 |

### 3.10 已知限制

- 默认的规则奖励只是玩具，真正的效果取决于你换上的奖励模型或可验证奖励。
- 为了代码清晰，没有实现分布式训练、混合精度、梯度检查点、自适应 KL 系数、早停等工程优化。
- PPO 中策略与 critic 共享骨干，是教学上最简洁的做法；规模变大后通常会拆成独立的 critic。
- 代码以讲解算法为主，改动超参数或接入新奖励时，建议先用很小的数据量跑通，再放大规模。
