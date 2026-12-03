# 《自然语言处理》课程配套实验指导大纲（个人 PC 适配版）

本实验体系面向《自然语言处理》专业课程设计，采用“统一工程规范 + 个人 PC 轻量化适配 + 分层递进实验 + 差异化主流指标 + 可视化闭环”的架构设计。全套共设 **12 个实验**，建议按 **“7 项必做 + 5 项选做/进阶”** 组织实施。

## 一、 全局统一实验规范约束

所有实验均须遵循以下工程与教学规范，保证代码结构、数据流转、训练监控与结果呈现高度一致：

### 1. 统一技术栈与依赖边界

* **基础科学计算与数据处理**：`numpy`、`pandas`、`scikit-learn`
* **词向量与语料建模**：`gensim`
* **深度学习与预训练/后训练生态**：`pytorch`、`transformers`、`peft`、`trl`
* **过程监控与结果可视化**：`tqdm`、`matplotlib`

### 2. 统一可复现性与工程目录结构

* **随机种子与环境日志**：固定 Python `random`、`numpy`、`torch` 及 CUDA 随机种子；实验启动时统一打印并记录运行设备（`cpu` / `cuda` / `mps`）、显存/内存配置、超参数字典与训练总耗时。
* **推荐统一目录结构**：

```text
nlp_lab_xx/
├── data/                  # 原始子集与冒烟测试（Smoke Test）样例数据
├── src/
│   ├── dataset.py         # 数据加载、清洗、分词与特征对齐
│   ├── model.py           # 模型定义（含自实现模块或 LoRA 配置）
│   ├── train.py           # 统一训练循环、tqdm 监控与 checkpoint 保存
│   └── evaluate.py        # 主流指标评估、切片/误差分析与可视化绘图
└── outputs/
    ├── checkpoints/       # 最佳模型权重与分词器配置
    ├── logs/              # metrics_history.csv（记录每步/每轮 loss 与指标）
    └── figures/           # Loss 曲线及任务专属效果展示图
```

### 3. 统一训练进程与 Loss 变化记录规范

* **进度与损失实时监控**：所有训练循环（无论是自建 PyTorch 训练环，还是基于 `transformers` / `trl` 的训练流程）必须使用 `tqdm` 实时展示当前 Epoch/Step 进度、学习率、`train_loss` 与 `val_loss`（或对齐阶段的 `reward/margin`）。
* **历史轨迹留存与曲线绘制**：每个 Step 或 Epoch 结束时，须将 `train_loss`、`val_loss` 及核心验证指标写入 `outputs/logs/metrics_history.csv`。训练完成后，必须统一生成 **Loss 变化曲线图**（需同时包含训练与验证曲线，并标注最佳验证点）。

### 4. 统一评估与“效果图”输出规范

* **按任务选用主流评估标准**：严禁不同任务“一刀切”仅看准确率，必须严格对应任务特性计算主流标准指标。
* **强制效果图与误差分析**：每个实验须在 `outputs/figures/` 中保存 Loss 曲线及至少 **1 张核心模型效果展示图**；实验报告末尾须附带至少 **3 条真实 Bad Case 的成因分析**。

## 二、 个人 PC 实验环境适配策略

鉴于学生主要在个人 PC（含纯 CPU 轻薄本、4GB–8GB 入门级独显本及 Apple Silicon 设备）上完成实验，所有实验遵循以下降本与兜底约束：

1. **轻量模型优先**：编码器类优先使用 60M–135M 参数级别模型（如 DistilBERT / RoBERTa-base / BGE-small）；生成与对齐类优先使用 **0.5B–1.5B 级开源小模型**（如 `Qwen2.5-0.5B/1.5B-Instruct` 或 `Qwen3-0.6B`），不强制本地微调 7B 及以上模型。
2. **微型冒烟测试 + 抽样子集训练**：
   * 每个实验先用 **3～6 条微型样例**在几十秒内跑通“数据 $\rightarrow$ 训练 $\rightarrow$ 保存 CSV $\rightarrow$ 评估画图”全链路；
   * 正式训练采用**抽样子集（数百至数千条）+ 少 Epoch（1～3 轮）+ 梯度累积（Gradient Accumulation）**，保证单次实验在几分钟至半小时内完成。
3. **自动设备回退与低显存防护**：代码须支持自动检测 `cuda` / `mps` / `cpu`；支持通过减小 `batch_size`、`max_length`（如 128/256）以及启用混合精度（`fp16`/`bf16`）避免内存或显存溢出（OOM）。

## 三、 核心必做实验详解（实验 1 – 实验 7）

### 实验 1：词向量表示与二维降维语义空间可视化【必做】

* **实验目标**：聚焦无监督词表示学习与语义几何结构，掌握 `gensim` 词向量训练、语义检索/类比测试及二维降维可视化方法（本实验不承担文本分类任务）。
* **实验内容与要求**：
  1. 准备通用中文短语料或领域词表语料，完成中文分词、清洗与词频统计；
  2. 使用 `gensim.models.Word2Vec` 训练词向量（可对比 CBOW 与 Skip-gram、`vector_size=64/100`、`window=5`），通过 `tqdm` 展示 epoch/训练进度及训练状态/Loss 变化；
  3. 开展近义/关联词检索与语义类比测试，并挑选代表性词汇进行 **PCA / t-SNE 二维降维可视化**。
* **预训练模型（可选）**：一般从零训练 `Word2Vec`；若需对比，可选轻量开源中文词向量/子词模型或用 `hfl/chinese-roberta-wwm-ext` / `BAAI/bge-small-zh-v1.5` 提取词/子词表示作对比。
* **数据集与规模**：通用中文短句或科普/百科摘要/领域术语语料，个人 PC 建议抽样 **10,000～30,000 条**短句；降维可视化精选 **100～200 个**代表性词。
* **冒烟测试样例**：

```text
[语料短句样例]
深度学习模型通过反向传播不断更新权重参数。
注意力机制帮助序列模型关注上下文中的关键信息。
训练神经网络时需要注意学习率设置与过拟合问题。

[二维降维可视化词汇分组样例]
模型与训练：梯度、反向传播、权重、收敛、过拟合、正则化
注意力与序列：注意力、查询、键、值、序列、上下文
评估与优化：损失、优化器、学习率、精度、召回率、泛化
```

* **主流评估标准**：**Top-K 近义/关联词检索准确率（Recall@K / Hit@K）**、**语义类比准确率（Analogy Accuracy）**及**同类词簇内平均余弦相似度**。
* **必备效果展示图**：
  1. `tqdm` 记录的训练进度与 Loss/收敛曲线；
  2. **Word2Vec 词向量二维降维语义空间图（PCA / t-SNE 散点 + 词标签标注，按语义类别着色）**；
  3. 典型词的 **Top-K 余弦相似度条形图**或**类比/簇内相似度对比图**。

### 实验 2：【新增专项】文本分类（TF-IDF 基线与神经网络分类器）【必做】

* **实验目标**：建立独立、完整的有监督文本分类实验闭环，对比传统稀疏特征线性分类器与 PyTorch 神经网络分类器（如 TextCNN / BiLSTM）在文本分类任务上的表现。
* **实验内容与要求**：
  1. 划分训练/验证/测试集，使用 `scikit-learn` 构建 **TF-IDF + 逻辑回归 / 线性 SVM** 基线；
  2. 使用 `pytorch` 构建轻量神经网络分类器（如 **TextCNN 或 BiLSTM**），在训练循环中使用 `tqdm` 展示每个 epoch/batch 的进度、`train_loss` 与 `val_loss`，保存 `metrics_history.csv`；
  3. 在测试集上完成评估，生成混淆矩阵与错误样本分析。
* **预训练模型**：本实验侧重传统特征与从零构建的轻量神经网络分类器，无需加载大型预训练语言模型。
* **数据集与规模**：中文新闻分类（如 THUCNews / 今日头条新闻子集）或情感分类（如 ChnSentiCorp），个人 PC 建议抽样 **2,000～8,000 条**短文本，按 8:1:1 划分训练/验证/测试集。
* **冒烟测试样例**：

```json
{"text": "显卡显存不足导致模型训练报OOM错误", "label": "计算机/技术"}
{"text": "今晚欧冠淘汰赛主场逆转晋级四强", "label": "体育"}
{"text": "央行下调逆回购利率支持实体经济", "label": "财经"}
```

* **主流评估标准**：**Macro-F1**、**Weighted-F1** 与 **Accuracy**（类别不平衡时重点看 **Macro-F1**）。
* **必备效果展示图**：
  1. 神经网络分类器的 **训练/验证 Loss 变化曲线**；
  2. **多模型指标对比图（Macro-F1 / Weighted-F1 / Accuracy 分组柱状图）**；
  3. **分类混淆矩阵热力图（Confusion Matrix）**。

### 实验 3：序列标注——命名实体识别（NER）【必做】

* **实验目标**：掌握 BIO/BIOES 序列标注体系、子词对齐（Subword Alignment）及实体级评估方法。
* **实验内容与要求**：
  1. 处理 BIO 标注数据，完成分词后的 `label_ids` 对齐（非首子词及特殊符号置 `-100`）；
  2. 使用 `pytorch` 构建 BiLSTM 序列标注模型或微调轻量 `transformers` 编码器，在 `tqdm` 进度条中输出每轮 loss 与验证指标，保存 Loss 变化曲线。
* **预训练模型**：自建 BiLSTM（无预训练权重）或轻量编码器 `distilbert/distilbert-base-multilingual-cased` / `hfl/chinese-roberta-wwm-ext`。
* **数据集与规模**：中文 NER 语料（如 MSRA-NER 或 CLUENER 抽样子集），个人 PC 取 **1,500～3,000 句**，`max_length=128`。
* **冒烟测试样例**：

```text
句子：张明在北京的清华大学参加了人工智能研讨会。
Tokens: ["张", "明", "在", "北", "京", "的", "清", "华", "大", "学", "参", "加", "了", "人", "工", "智", "能", "研", "讨", "会", "。"]
Labels: ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O", "B-ORG", "I-ORG", "I-ORG", "I-ORG", "O", "O", "O", "O", "O", "O", "O", "O", "O", "O", "O"]
```

* **主流评估标准**：**实体级严格匹配（Strict Span-level）Precision、Recall 与 Micro-F1 / Macro-F1**（避免朴素 Token Accuracy 因 `O` 标签过多造成虚高）。
* **必备效果展示图**：
  1. 训练/验证 Loss 变化曲线；
  2. **各实体类别（PER/LOC/ORG 等）F1 水平柱状图**；
  3. **实体预测错误类型分布图**（漏检 FN、误检 FP、边界偏移、类型混淆）。

### 实验 4：序列生成——机器翻译【必做】

* **实验目标**：理解编码器-解码器（Seq2Seq）架构、注意力机制、Teacher Forcing 与自回归解码策略。
* **实验内容与要求**：
  1. 构建双语词表或分词器，规范处理 `<bos>`、`<eos>`、`<pad>` 及变长 Padding Mask；
  2. 使用 `pytorch` 实现带注意力机制的 Seq2Seq 模型（或微调轻量翻译模型），用 `tqdm` 监控 batch/epoch 进度与交叉熵 loss 下降，保存 Loss 曲线。
* **预训练模型**：推荐从零训练轻量 Seq2Seq + Attention（更适合个人 PC 与原理掌握）；可选小型 MarianMT / Opus-MT 变体作对比。
* **数据集与规模**：中英或英德短句平行语料（如 IWSLT / Tatoeba 短句对子集），取 **5,000～15,000 对短句**（源/目标句长 $\le 32$），词表上限 **5,000～8,000**。
* **冒烟测试样例**：

```json
{"src": "We train the model on a small dataset.", "tgt": "我们在一个小数据集上训练这个模型。"}
{"src": "Attention helps focus on relevant words.", "tgt": "注意力机制有助于关注相关的词。"}
{"src": "Please check the loss curve after training.", "tgt": "训练结束后请检查损失曲线。"}
```

* **主流评估标准**：**BLEU**（Corpus BLEU / sacreBLEU）与 **chrF / chrF++**，可辅以 **TER（Translation Edit Rate）**。
* **必备效果展示图**：
  1. 训练/验证 Loss 变化曲线；
  2. **句级 BLEU 得分分布直方图/箱线图**；
  3. **源句长度与翻译得分关系散点图**（观察长句翻译性能衰减）。

### 实验 5：Transformer 模型核心组件自实现与注意力分析【必做】

* **实验目标**：深入理解缩放点积注意力、多头注意力、位置编码、残差连接与层归一化及因果掩码（Causal Mask）的底层数学与张量实现。
* **实验内容与要求**：
  1. **严禁直接调用 `nn.Transformer` 高层黑盒**，必须用 `pytorch` 从零编写 Multi-Head Attention、Feed-Forward Network、Positional Encoding 及 Encoder/Decoder 模块；
  2. 在字符级语言建模或序列规则任务上训练（推荐 `d_model=128`、`n_layers=2`、`n_heads=4`），使用 `tqdm` 监控不同注意力头数或学习率下的 Loss 轨迹。
* **预训练模型**：**无**（全模块手写并从零训练）。
* **数据集与规模**：小型字符级文本语料（如《唐诗三百首》/短篇小说子集 2,000～5,000 行）或合成序列排序/拷贝数据集。
* **冒烟测试样例**：

```text
[字符级语料样例]
春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。

[序列排序/拷贝规则样例]
输入: 7 2 9 1 5 <eos>
目标: 1 2 5 7 9 <eos>
```

* **主流评估标准**：语言建模/序列预测任务采用 **困惑度（Perplexity, PPL）** 与 **Cross-Entropy Loss**；分类变体任务辅以 **Macro-F1 / Accuracy**。
* **必备效果展示图**：
  1. 多组超参数下的 **Loss 与 PPL 变化曲线**；
  2. **多头注意力权重热力图（Attention Heatmap）**，直观展示不同注意力头关注的局部或长距离依赖模式。

### 实验 6：预训练与微调（全量微调 vs. PEFT / LoRA）【必做】

* **实验目标**：掌握预训练迁移学习范式与学习率 Warmup/Decay 策略，定量对比全量微调与 `peft`（LoRA）在参数量、显存/内存占用、训练速度与下游精度上的权衡。
* **实验内容与要求**：
  1. 加载 `transformers` 预训练模型，分别实施**全量微调**与基于 `peft` 的 **LoRA 微调**；
  2. 统计并打印两种方案的可训练参数占比、峰值显存/内存及单轮耗时，利用 `tqdm` 或回调记录完整 `train_loss` 与 `val_loss` 曲线。
* **预训练模型**：`hfl/chinese-roberta-wwm-ext` 或 `distilbert/distilbert-base-multilingual-cased`（约 100M–135M 参数级别，个人 PC 可顺利完成全量与 LoRA 对比）。
* **数据集与规模**：短文本情感或主题分类数据集（如 ChnSentiCorp / 新闻子集）或短摘要数据集，取 **1,000～3,000 条**样本，`max_length=128`。
* **冒烟测试样例**：

```json
{"text": "电池续航比上一代明显提升，日常办公一天不用充电。", "label": 1}
{"text": "包装破损严重，客服处理问题拖沓，体验很差。", "label": 0}
{"text": "屏幕色彩还原度不错，但机身发热在负载高时较明显。", "label": 1}
```

* **主流评估标准**：分类任务采用 **Macro-F1**、**Accuracy** 与 **ROC-AUC**（若改用短文本摘要或问答数据则采用 **ROUGE-1/2/L** 或 **EM / Token-F1**）。
* **必备效果展示图**：
  1. 全量微调与 LoRA 的 **Loss 收敛对比曲线**；
  2. **“可训练参数占比 / 峰值显存 vs. 下游核心指标”双指标对比图**。

### 实验 7：大语言模型指令微调（SFT）与偏好对齐（DPO）【必做】

* **实验目标**：掌握开源小参数大语言模型的监督微调（SFT）与直接偏好优化（DPO）流程，理解 Chat Template、Loss Masking 与偏好 Reward Margin 机制。
* **实验内容与要求**：
  1. 基于 `transformers` + `peft` + `trl`（`SFTTrainer` 与 `DPOTrainer`），结合 LoRA 在指令数据与偏好对数据上开展后训练；
  2. 使用 `tqdm` 与训练日志追踪 `sft_loss`、`dpo_loss`、`rewards/chosen`、`rewards/rejected` 及 `rewards/margins` 的动态变化。
* **预训练模型**：个人 PC 强烈推荐 **0.5B–1.5B 级模型**，如 `Qwen/Qwen2.5-0.5B-Instruct`、`Qwen/Qwen2.5-1.5B-Instruct` 或 `Qwen/Qwen3-0.6B`。
* **数据集与规模**：
  * SFT：中文通用指令微调子集（如 Alpaca-zh / Firefly 抽样），个人 PC 取 **500～1,000 条**，`max_seq_length=256/512`；
  * DPO：开源偏好对子集（如中文 HH-RLHF 抽样），取 **300～600 对**，运行 **50～200 steps**。
* **冒烟测试样例**：

```json
// SFT 样例
{"instruction": "用两句话解释什么是过拟合。", "input": "", "output": "过拟合是指模型在训练集上表现很好，但在未见过的新数据上泛化能力差。常见原因是模型容量过大、训练数据过少或训练轮数过多。"}

// DPO 样例
{"prompt": "如何快速排查PyTorch训练中的NaN loss？",
 "chosen": "建议按顺序排查：1）检查学习率是否过大或梯度爆炸，可加入梯度裁剪；2）检查输入数据是否存在NaN/Inf或除零；3）混合精度训练时改用bfloat16或开启GradScaler防下溢。",
 "rejected": "随便改改batch size就行，NaN一般不影响最终结果。"}
```

* **主流评估标准**：客观问答/指令遵循采用 **IFEval 约束通过率**、**Exact Match / Pass@k** 或多选基准准确率；偏好对齐采用 **Win Rate（偏好胜率）**、**Reward Margin** 与 **基于结构化 Rubric 的 LLM-as-a-Judge 评分**（需配合人工抽检）。
* **必备效果展示图**：
  1. **SFT Loss 曲线**与 **DPO Loss / Chosen-Rejected Reward Margin 演变曲线**；
  2. **基座模型、SFT 模型与 DPO 模型多维度表现对比柱状图/雷达图**。

## 四、 进阶与前沿扩展实验（实验 8 – 实验 12，选做）

### 实验 8：语义表示与对比学习（Bi-Encoder 文本匹配/检索）【选做】

* **实验目标**：衔接传统词向量与现代检索增强生成（RAG），理解双编码器架构与 InfoNCE / Multiple Negatives Ranking Loss 对比学习机制。
* **实验内容与要求**：构建 Bi-Encoder 句向量模型，利用批内负样本（In-batch Negatives）或困难负样本进行对比训练；使用 `tqdm` 监控 Loss 变化，对比微调前后正负样本余弦相似度分布及检索精度提升。
* **预训练模型**：`BAAI/bge-small-zh-v1.5` 或 `hfl/chinese-roberta-wwm-ext`。
* **数据集与规模**：中文语义相似度或问答匹配数据集（如 LCQMC / BQ Corpus / DuReader 抽样），取 **2,000～5,000 对**，`max_length=128`。
* **冒烟测试样例**：

```json
{"query": "Python虚拟环境怎么导出依赖列表？", "pos": "使用 pip freeze > requirements.txt 可以导出当前环境依赖。"}
{"query": "什么是余弦相似度？", "pos": "余弦相似度通过计算两个向量夹角的余弦值衡量方向相似性。"}
```

* **主流评估标准**：**MRR@K**、**Recall@K** 或 **NDCG@K**（若为句对打分任务补充 **Spearman 相关系数**）。
* **必备效果展示图**：对比训练 Loss 曲线；**微调前后正负样本余弦相似度分布重叠对比直方图**及 **Recall@K / MRR@K 柱状图**。

### 实验 9：解码策略、可控生成与结构化输出【选做】

* **实验目标**：掌握推理阶段的解码超参数调控及结构化输出（JSON/Schema）约束能力，理解生成质量、多样性与格式合规性之间的权衡。
* **实验内容与要求**：固定同一轻量化指令模型权重，系统对比 Greedy、Beam Search 及多组 `temperature`、`top_p`、`repetition_penalty` 设置在开放续写与结构化信息抽取任务上的表现，接入 JSON 解析器自动校验格式合法性。
* **预训练模型**：`Qwen/Qwen2.5-0.5B-Instruct` / `Qwen/Qwen2.5-1.5B-Instruct` 或 `Qwen/Qwen3-0.6B`（纯推理实验，个人 PC 负担轻）。
* **数据集与规模**：信息抽取或结构化问答测试集 **50～200 条**。
* **冒烟测试样例**：

```json
{"text": "2026年10月，李华在广州入职星河智能科技有限公司，担任算法工程师。",
 "schema_prompt": "请从文本中抽取字段 {\"时间\": ..., \"人物\": ..., \"地点\": ..., \"机构\": ..., \"职位\": ...}，仅输出合法JSON。"}
```

* **主流评估标准**：**Schema / JSON 合法率（Valid Format Rate）**、**Distinct-N（生成多样性）** 以及抽取字段精确匹配 F1。
* **必备效果展示图**：不同解码策略下的**格式合规率与多样性/准确率权衡折线图**；生成长度分布箱线图。

### 实验 10：鲁棒性测试、切片评估与细粒度误差分析【选做】

* **实验目标**：培养严谨的 AI 评测思维，突破单一测试集平均分局限，学会诊断模型在分布偏移（OOD）与字符噪声下的退化规律。
* **实验内容与要求**：直接复用实验 2、实验 3 或实验 6 已训练好的轻量模型；编写脚本对测试集注入不同比例（5%、10%、20%）的字符级扰动（同音字/形近字替换、随机删字），并按文本长度或实体密度划分数据切片进行评测。
* **预训练模型**：复用实验 2、实验 3 或实验 6 的本地最佳 Checkpoint（无需重新训练）。
* **数据集与规模**：复用实验 2、实验 3 或实验 6 的验证/测试集及其自动生成的扰动变体。
* **冒烟测试样例**：

```text
原始文本：这套耳机降噪效果很好，地铁里听歌很清楚。
扰动(10%字替换)：这套耳机降噪效果很耗，地铁里听歌很清出。
```

* **主流评估标准**：沿用原任务主流指标（Macro-F1、实体级 F1 或 BLEU/EM），并报告 **鲁棒性保留率（Robustness Retention = 扰动集指标 / 干净集指标）**。
* **必备效果展示图**：**不同扰动强度或文本长度切片下的性能衰减折线图**；细粒度错误归因分类柱状图。

### 实验 11：【前沿扩展】检索增强生成（RAG）与重排序（Rerank）【选做】

* **实验目标**：理解“向量粗排 + 交叉编码器精排 + 大模型基于上下文生成”的完整 RAG 流水线，掌握检索质量与生成忠实度的解耦评估。
* **实验内容与要求**：构建本地文档分块、双编码器向量检索与 Reranker 精排流水线（若对 Reranker 或检索适配器做轻量微调，须用 `tqdm` 记录进度与 Loss 曲线），对比“无检索 / 仅向量检索 / 检索 + 重排序”三组端到端回答效果。
* **预训练模型**：检索模型 `BAAI/bge-small-zh-v1.5`，精排模型 `BAAI/bge-reranker-base`，生成模型 `Qwen/Qwen2.5-0.5B-Instruct` / `1.5B-Instruct` 或 `Qwen/Qwen3-0.6B`。
* **数据集与规模**：课程讲义、技术手册或百科短文切片库（个人 PC 控制在 **50～300 个文档块**，评测问题 **30～100 题**）。
* **冒烟测试样例**：

```json
// 文档块
{"doc_id": "doc_01", "content": "LoRA通过在原始线性层旁路添加低秩矩阵分解（秩r通常取4、8、16），冻结原权重并仅训练少量新增参数，从而显著降低微调显存占用。"}

// 评测问题
{"question": "LoRA是如何降低微调显存占用的？", "gold_doc_id": "doc_01", "answer_key_points": ["冻结原权重", "低秩矩阵分解", "仅训练少量新增参数"]}
```

* **主流评估标准**：
  * **检索阶段**：**Recall@K**、**MRR** 或 **NDCG@K**；
  * **生成阶段**：**Context Precision / Recall**、**Faithfulness（上下文忠实度/幻觉率）** 与 **Answer Relevancy**。
* **必备效果展示图**：不同 Top-K 与重排序策略下的 **Recall@K / NDCG 对比曲线**；三组系统（无检索 / 仅召回 / 召回+重排）的**忠实度与相关性分组柱状图**。

### 实验 12：【前沿扩展】推理强化与可验证奖励微调（RLVR / GRPO 思路）【选做】

* **实验目标**：顺应大模型从“直觉快思考”向“推理链（CoT）与可验证奖励优化”演进的前沿趋势，体验基于确定性规则/代码断言的奖励采样训练。
* **实验内容与要求**：选用具备确定性标准答案或自动校验规则的推理任务，基于 `trl` 或自定义 PyTorch 采样循环训练轻量模型；用 `tqdm` 监控 rollout 步数、训练 Loss 与可验证 Reward 均值变化（个人 PC 建议小 `group_size=2/4`、`max_new_tokens=128/256`、训练 **50～150 步**）。
* **预训练模型**：`Qwen/Qwen2.5-0.5B-Instruct` 或 `Qwen/Qwen3-0.6B`。
* **数据集与规模**：小学/初中数学应用题、单函数 Python 编程题或严格格式/JSON 约束任务，个人 PC 建议取 **200～1,000 条**样本。
* **冒烟测试样例**：

```json
{"prompt": "一个书架有3层，每层放12本书，拿走5本后还剩多少本？请先写出计算步骤，最后用 #### 给出最终数字。",
 "ground_truth": "31"}

{"prompt": "编写Python函数 add_positive(a, b)，若a和b都大于0则返回a+b，否则返回0。",
 "test_assert": "assert add_positive(3, 5) == 8 and add_positive(-1, 4) == 0"}
```

* **主流评估标准**：**Pass@1（代码执行通过或数值精确匹配）**、**格式/规则合规率（Format Adherence）** 以及 **平均推理长度（Token Length）**。
* **必备效果展示图**：训练过程中的 **Reward 均值曲线与 Loss 曲线**；**平均响应长度随训练步数的演变曲线**及训练前后准确率对比图。

## 五、 12 项实验全景速查表

| 编号与名称 | 性质 | 个人 PC 推荐模型/架构 | 核心库侧重 | 主流评估标准 | 必备效果展示图 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 词向量表示与二维降维可视化** | 必做 | `Word2Vec`（64/100维） | `gensim`, `numpy`, `pandas`, `matplotlib` | Recall@K / Hit@K, 类比准确率, 簇内余弦相似度 | 训练进度/曲线、**词向量二维降维语义空间图**、相似度/类比图 |
| **2. 文本分类（专项）** | 必做 | TF-IDF + 线性模型 / TextCNN / BiLSTM | `scikit-learn`, `pytorch`, `numpy`, `pandas` | Macro-F1, Weighted-F1, Accuracy | 训练/验证 Loss 曲线、指标对比柱状图、混淆矩阵热力图 |
| **3. 序列标注（NER）** | 必做 | BiLSTM 或 `DistilBERT` / `RoBERTa-base` | `pytorch`, `transformers`, `numpy`, `pandas` | 实体级 Strict P / R / F1 | Loss 曲线、分实体 F1 图、错误类型分布图 |
| **4. 序列生成（机器翻译）** | 必做 | 自建轻量 Seq2Seq + Attention | `pytorch`, `numpy`, `pandas` | BLEU, chrF / chrF++ | Loss 曲线、句级 BLEU 分布图、句长-得分图 |
| **5. Transformer 自实现** | 必做 | 纯手写小型 Transformer（2层4头） | `pytorch`, `numpy`, `pandas` | Perplexity (PPL), CE Loss | Loss/PPL 曲线、**多头注意力热力图** |
| **6. 预训练与微调（全量 vs LoRA）** | 必做 | `chinese-roberta-wwm-ext` / `DistilBERT` | `transformers`, `peft`, `pytorch` | Macro-F1 / Acc 或 ROUGE / EM | 全量 vs LoRA Loss 曲线、显存/参数-性能对比图 |
| **7. 大语言模型（SFT 与 DPO）** | 必做 | `Qwen2.5-0.5B/1.5B` 或 `Qwen3-0.6B` | `transformers`, `peft`, `trl` | 基准 Acc/Pass@k、Win Rate、Rubric | SFT/DPO Loss 与 Reward Margin 图、阶段对比图 |
| **8. 对比语义检索（Bi-Encoder）** | 选做 | `bge-small-zh-v1.5` / `RoBERTa-base` | `pytorch`, `transformers` | MRR@K, Recall@K, NDCG@K | 对比 Loss 曲线、正负样本相似度分布/检索图 |
| **9. 解码策略与结构化输出** | 选做 | `Qwen2.5-0.5B/1.5B` 或 `Qwen3-0.6B` | `transformers`, `numpy`, `pandas` | JSON/Schema 合法率、Distinct-N、F1 | 解码策略权衡折线图、生成长度分布图 |
| **10. 鲁棒性与细粒度误差分析** | 选做 | 复用实验 2、3 或 6 本地模型 | `scikit-learn`, `pandas`, `matplotlib` | 原任务主指标、鲁棒性保留率 | 扰动/切片性能衰减折线图、错误归因分布图 |
| **11. RAG 与重排序（Rerank）** | 选做 | `bge-small` + `bge-reranker` + `0.5B LLM` | `transformers`, `pytorch` | Recall@K, MRR/NDCG, Faithfulness | 检索指标曲线、忠实度与相关性分组对比图 |
| **12. 可验证奖励推理（RLVR）** | 选做 | `Qwen2.5-0.5B` 或 `Qwen3-0.6B` | `trl`, `peft`, `transformers` | Pass@1、格式合规率、平均长度 | Reward/Loss 曲线、推理长度与准确率对比图 |