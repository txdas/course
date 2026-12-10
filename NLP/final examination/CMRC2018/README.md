# 基于 BERT / DistilBERT 的 CMRC2018 中文抽取式问答系统

本项目基于 **Python** 与 Hugging Face 生态（`transformers`、`datasets`、`Gradio`），在中文阅读理解数据集 **CMRC2018** 上完成抽取式问答（Extractive Question Answering）模型的微调、滑动窗口推理、字符级 EM/F1 评估以及交互式前端演示。

---

## 一、 核心原理与指标速览

### 1. 抽取式问答（Extractive QA）任务建模与损失函数

给定问题 $Q$ 与阅读篇章 $C$，模型将二者拼接为如下输入序列送入预训练编码器（如 BERT 或 DistilBERT）：

```text
[CLS] Q [SEP] C [SEP]
```

设编码器输出的第 $t$ 个 token 的隐状态向量为 $\mathbf{h}_t \in \mathbb{R}^d$。问答输出层通过两组可学习的线性投影向量 $\mathbf{w}_s, \mathbf{w}_e \in \mathbb{R}^d$ 分别预测每个位置作为答案**起始位置（Start）**与**结束位置（End）**的未归一化得分（logits）：

$$s_t = \mathbf{w}_s^\top \mathbf{h}_t, \quad e_t = \mathbf{w}_e^\top \mathbf{h}_t$$

#### 训练阶段损失函数
设真实答案在序列中对应的起始 token 下标为 $y_{\text{start}}$，结束 token 下标为 $y_{\text{end}}$（若答案未完整落在当前滑动窗口内，则起止标签均指向 `[CLS]` 的索引 `0`）。训练目标为起始位置与结束位置交叉熵损失的平均值：

$$\mathcal{L} = \frac{1}{2}\Big(\text{CrossEntropy}(\mathbf{s}, y_{\text{start}}) + \text{CrossEntropy}(\mathbf{e}, y_{\text{end}})\Big)$$

#### 推理阶段跨度解码
推理时仅在篇章（Context）对应的有效 token 区间内搜索合法起止下标 $(i, j)$，满足 $0 \le i \le j < L$ 且最大答案长度限制 $j - i + 1 \le \text{max\_answer\_len}$（默认设为 $30$），选取联合得分最高的跨度：

$$(i^*, j^*) = \arg\max_{i,j} (s_i + e_j)$$

随后利用分词器生成的 `offset_mapping` 将 token 索引 $(i^*, j^*)$ 映射回原始篇章的字符起止区间 $[c_{\text{start}}, c_{\text{end}})$，截取原文子串作为最终预测答案。

---

### 2. CMRC2018 评价指标（EM 与 F1）

中文抽取式问答采用**字符级（Character-level）**匹配评估，计算前需对预测文本与标准答案进行规范化处理（去除空白字符、统一大小写并过滤常见中英文标点符号）。

* **Exact Match（EM，精确匹配率）**：
  预测答案与参考答案在规范化后**完全一致**记为 $1$，否则记为 $0$。该指标对边界极为敏感，多一字或少一字均会导致 EM 计为 $0$。

* **F1 Score（字符级 F1 值）**：
  将规范化后的预测答案与参考答案拆分为单字序列，统计交集字符数量，计算精确率 $P$ 与召回率 $R$ 的调和平均数：

  $$P = \frac{|\text{Pred} \cap \text{Gold}|}{|\text{Pred}|}, \quad R = \frac{|\text{Pred} \cap \text{Gold}|}{|\text{Gold}|}, \quad F_1 = \frac{2PR}{P+R}$$

对于存在多个标准参考答案的样本，取模型预测结果与所有参考答案对比后的最高 EM 和最高 F1 作为该样本得分，最终对验证集所有样本求平均（以百分比展示）。

---

## 二、 项目目录与环境依赖

### 1. 项目目录结构

```text
cmrc2018_qa/
├── README.md                 # 项目说明文档
├── requirements.txt          # Python 依赖清单
├── src/
│   ├── metrics.py            # CMRC2018 中文字符级 EM / F1 评估实现
│   ├── preprocess.py         # 长篇章滑动窗口切分与字符-Token 标签对齐
│   ├── train_eval.py         # BERT / DistilBERT 微调、后处理解码与验证集评估
│   └── app.py                # 基于 Gradio 的交互式问答前端
└── outputs/                  # 存放微调模型权重、评估指标日志及错误样例
```

### 2. 环境依赖（`requirements.txt`）

建议使用 Python 3.9+ 及支持 CUDA 的 PyTorch 环境运行本项目：

```text
torch>=2.1.0
transformers>=4.40.0
datasets>=2.18.0
accelerate>=0.28.0
gradio>=4.20.0
numpy>=1.24.0
tqdm>=4.66.0
```

安装依赖命令：

```bash
pip install -r requirements.txt
```

---

## 三、 快速开始

### 1. 模型微调与评估

运行 `src/train_eval.py` 进行训练与验证集评估，训练完成后将在指定 `--output_dir` 下保存模型权重、`metrics.json`（训练日志与最终 EM/F1）以及 `error_cases.json`（错误样例汇总）：

```bash
# 微调 BERT 中文基座模型
python src/train_eval.py \
  --model_name bert-base-chinese \
  --output_dir outputs/bert-base-chinese \
  --epochs 2 \
  --batch_size 16 \
  --lr 3e-5

# 微调 DistilBERT 模型（对比实验）
python src/train_eval.py \
  --model_name distilbert-base-multilingual-cased \
  --output_dir outputs/distilbert-mbert \
  --epochs 2 \
  --batch_size 16 \
  --lr 3e-5
```

### 2. 启动 Gradio 交互演示

加载微调完成的模型权重启动本地 Web 交互界面：

```bash
python src/app.py --model_dir outputs/bert-base-chinese
```