# 实验三：序列标注——命名实体识别（NER）

基于 MSRA-NER 中文新闻语料，微调轻量预训练编码器 `bert-base-chinese`（101M 参数）完成
**PER / LOC / ORG** 三类实体的 BIO 序列标注，采用**实体级严格匹配（strict span）**评估，
并给出分类别 F1 与四类错误（漏检 / 误检 / 边界偏移 / 类型混淆）的归因分析。

## 1. 环境与数据

- Python 3.12，依赖见 `requirements.txt`
- 运行设备自动检测 `cuda` / `mps` / `cpu`（本机为 Apple Silicon `mps`）
- 模型：`bert-base-chinese`（本地 HuggingFace 缓存，101,682,439 参数，离线可用）
- 数据：`~/data/datasets/msra/{train,test}.txt`
  - CoNLL 格式：每行 `字\t标签`，空行分句
  - 标签体系：`O, B-PER, I-PER, B-LOC, I-LOC, B-ORG, I-ORG`
  - 训练集 46,364 句，测试集 4,365 句

| 划分 | 句数 | PER | LOC | ORG | 平均句长 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| train（抽样） | 3,000 | 1,160 | 2,362 | 1,375 | 47.5 |
| validation | 800 | 298 | 615 | 408 | 46.0 |
| test（官方） | 4,365 | 1,973 | 2,877 | 1,331 | 39.5 |

> 实体数为**未截断**原始句子统计；评估以 `max_len=128` 截断后的文本为准，
> 测试集因此损失约 10.1% 的实体（6,181 → 5,558）。

## 2. 运行

```bash
cd nlp_lab_03
pip install -r requirements.txt

# 冒烟测试：160 句训练 / 64 句验证 / 64 句测试，2 epoch，约 30 秒
python -m src.train --smoke
python -m src.evaluate --smoke

# 正式实验：3,000 句训练 / 800 句验证 / 4,365 句测试，3 epoch，约 8 分钟（MPS）
python -m src.train
python -m src.evaluate
```

冒烟测试的输出文件与 checkpoint 均带 `_smoke` 后缀，不会覆盖正式结果。

## 3. 目录结构

```text
nlp_lab_03/
├── src/
│   ├── dataset.py           # CoNLL 解析、训练/验证划分、字符级子词对齐
│   ├── model.py             # 预训练编码器 + 7 类 token 分类头
│   ├── metrics.py           # BIO 解码、span 抽取、strict P/R/F1、错误归因
│   ├── train.py             # 手写训练循环、tqdm、metrics_history.csv、checkpoint
│   ├── evaluate.py          # 测试集评估、分类别 F1、错误类型图、错误样例导出
│   └── utils.py             # 种子、设备、中文字体、环境日志
├── outputs/
│   ├── checkpoints/         # bert_ner/（模型 + tokenizer）
│   ├── logs/                # 指标 CSV、错误样例、运行配置
│   └── figures/             # Loss 曲线、分类别 F1、错误类型分布
├── reports/lab03_report.md
└── requirements.txt
```

## 4. 方法与指标

| 模块 | 设计 |
| :--- | :--- |
| 对齐 | 字符级输入 `is_split_into_words=True`；每字符首子词保留标签，`[CLS]/[SEP]/[PAD]` 与非首子词置 `-100` |
| 模型 | `AutoModelForTokenClassification(num_labels=7)`，加载 `bert-base-chinese` 权重 |
| 训练 | AdamW（lr=3e-5、weight_decay=0.01）、线性 warmup 10% + 衰减、batch=16、`max_len=128`、3 epoch、梯度裁剪 1.0 |
| 模型选择 | 按验证集实体级 Micro-F1 保存最佳 checkpoint（patience=2） |
| 解码 | 子词预测经 `word_ids` 还原到字符级，BIO → `(start, end, type)` span |
| 评估 | 实体级**严格匹配**：span 边界与类型完全一致才计 TP；报告 Micro/Macro P/R/F1 与分类别指标 |
| 错误归因 | 未精确匹配的 gold/pred 按最大重叠贪心配对：同类 → 边界偏移，异类 → 类型混淆；无配对 → 漏检/误检 |

> 不使用朴素 token 级准确率：`O` 标签占比约 87%，token 准确率会虚高至 0.95 以上，
> 无法反映实体识别质量。

## 5. 输出文件

- `outputs/logs/metrics_history.csv`：每 epoch 的 train/val loss、P/R、Micro/Macro-F1、耗时
- `outputs/logs/metrics_summary.csv`：测试集实体级 Micro 指标
- `outputs/logs/per_type_metrics.csv`：PER/LOC/ORG 的 P/R/F1/support
- `outputs/logs/error_types.csv`：漏检 / 误检 / 边界偏移 / 类型混淆计数
- `outputs/logs/errors_samples.csv`：626 条错误句子及其 gold / pred 实体，供 Bad Case 分析
- `outputs/logs/run_config.json`、`evaluation.json`：环境、超参、完整评估结果
- `outputs/figures/loss_curve.png`：训练/验证 Loss + 验证 Micro-F1，标注最佳 epoch
- `outputs/figures/entity_f1.png`：三类实体 P/R/F1 分组柱状图
- `outputs/figures/error_types.png`：错误类型分布柱状图
- `outputs/checkpoints/bert_ner/`：最佳模型权重与 tokenizer

## 6. 主要结果

| 指标 | 数值 |
| :--- | ---: |
| 测试集实体级 Precision | 0.8397 |
| 测试集实体级 Recall | 0.8774 |
| **Micro-F1** | **0.8581** |
| Macro-F1 | 0.8588 |
| PER F1（1,401） | 0.9510 |
| LOC F1（2,850） | 0.8525 |
| ORG F1（1,302） | 0.7728 |

最佳 epoch=2（验证 Micro-F1 0.8856），训练总耗时约 440 秒。
详细分析与 Bad Case 见 [`reports/lab03_report.md`](reports/lab03_report.md)。
