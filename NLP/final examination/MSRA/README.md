# MSRA 中文命名实体识别（NER）系统

基于 **Python + Hugging Face `transformers` + `seqeval` + `Gradio`** 的中文命名实体识别工程，面向 **MSRA** 数据集（人名 `PER`、地名 `LOC`、机构名 `ORG`），完整实现子词切分下的 **BIO 标签对齐**、`-100` 损失掩码以及基于 `seqeval` 的**严格实体级评估**与本地交互演示。

---

## 一、 核心技术逻辑

### 1. `word_ids()` 驱动的 BIO 标签对齐

MSRA 标注采用 `BIO` 体系（共 7 类标签：`O`、`B-PER`、`I-PER`、`B-ORG`、`I-ORG`、`B-LOC`、`I-LOC`）。当分词器以 `is_split_into_words=True` 对原始字/词序列进行子词切分时，`tokenized.word_ids(batch_index=i)` 会返回每个子词对应的原始词/字索引 `word_idx`（特殊符号如 `[CLS]`、`[SEP]`、`[PAD]` 返回 `None`）：

* **特殊符号（`word_idx is None`）**：统一赋值为 `-100`。PyTorch `CrossEntropyLoss(ignore_index=-100)` 会自动忽略这些位置，避免特殊标记与填充位污染梯度更新。
* **词/字首子词（`word_idx != previous_word_idx`）**：保留该原始词/字对应的标注类别 ID。
* **词/字后续子词（`word_idx == previous_word_idx`）**：当单个词/字被拆分为多个子词时，若原标签为 `B-XXX`，后续子词应转为对应的 `I-XXX`（原为 `O` 或 `I-XXX` 则保持对应状态）。
* **推理还原对齐**：评估与推理阶段，将每个原始词/字首子词对应的预测标签映射回原始序列长度，保证与标准标注序列逐位对齐。

### 2. 实体级（Entity-level）评估机制

与字/Token 级分类准确率不同，命名实体识别更关注完整实体跨度的识别质量：

* **严格跨度匹配**：`seqeval`（配置 `mode="strict"`, `scheme=IOB2`）会将连续的 `B-TYPE` 与 `I-TYPE` 还原为完整实体跨度 `(entity_type, start_idx, end_idx)`。只有当**实体类别**与**起止边界**同时完全一致时，才计为一次正确预测（TP）。
* **多粒度指标输出**：在严格实体匹配下统计整体与各类别（`PER`、`LOC`、`ORG`）的精确率（Precision）、召回率（Recall）与调和平均数 $F_1$，同时配合错误样例导出分析边界切分偏差与类别混淆问题。

---

## 二、 项目目录结构

```text
msra_ner_project/
├── README.md             # 项目说明文档
├── requirements.txt      # 运行环境依赖清单
├── src/
│   ├── labels.py         # MSRA BIO 标签表与 B->I 标签转换工具
│   ├── data_loader.py    # 数据加载（支持 HF Hub 或本地 BIO 文本）与 word_ids 对齐
│   ├── train_eval.py     # BERT / DistilBERT 微调、seqeval 实体级评估与错误样例导出
│   └── app.py            # Gradio 交互式中文 NER 前端
└── outputs/              # 保存模型权重、评估报告、指标 JSON 与错误样例
```

---

## 三、 环境依赖与安装

### 1. `requirements.txt`

```text
torch>=2.1.0
transformers>=4.40.0
datasets>=2.18.0
seqeval>=1.2.2
gradio>=4.20.0
numpy>=1.24.0
tqdm>=4.66.0
```

### 2. 安装命令

建议在独立的 Conda 或虚拟环境中安装依赖：

```bash
# 创建并激活虚拟环境（示例使用 Python 3.10+）
conda create -n msra_ner python=3.10 -y
conda activate msra_ner

# 安装依赖包
pip install -r requirements.txt
```

---

## 四、 快速运行示例

```bash
# 1. 微调 BERT 中文基座模型
python src/train_eval.py --local_data_dir ~/data/datasets/msra --model_name bert-base-chinese --output_dir outputs/bert-base-chinese --epochs 3 --batch_size 32 --lr 3e-5

python src/train_eval.py \
  --model_name bert-base-chinese \
  --local_data_dir ~/data/datasets/msra \
  --output_dir outputs/bert-chinese-lora \
  --use_lora \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --merge_lora \
  --epochs 1 \
  --batch_size 32 \
  --lr 1e-4
  
# 2. 启动 Gradio 交互演示界面
python src/app.py --model_dir outputs/bert-chinese-lora
```
