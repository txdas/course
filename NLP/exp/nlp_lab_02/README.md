# 实验二：文本分类——TF-IDF 基线与 TextCNN 神经网络分类器

基于 ChnSentiCorp 中文评论情感分类数据集，对比 **TF-IDF + 逻辑回归 / LinearSVC**
稀疏特征基线与**从零训练的 TextCNN**，完整输出训练 Loss 曲线、多模型指标对比柱状图、
混淆矩阵与错误样本分析。

## 1. 环境与数据

- Python 3.12，依赖见 `requirements.txt`
- 运行设备自动检测 `cuda` / `mps` / `cpu`（本机为 Apple Silicon `mps`）
- 数据：`~/data/datasets/ChnSentiCorp`
  - `train.csv` 9,600 条、`validation.csv` 1,200 条、`test.csv` 1,200 条
  - 标签 `0=负面`、`1=正面`，正负基本平衡
- 训练集按标签**分层抽样 6,000 条**（大纲建议 2,000～8,000），验证/测试使用完整划分
- 中文分词使用 `jieba`，分词结果缓存在 `data/cache/`，避免重复分词

## 2. 运行

```bash
cd nlp_lab_02
pip install -r requirements.txt

# 冒烟测试：240 条训练、120 条验证/测试，2 epoch，约 5 秒
python -m src.train --smoke
python -m src.evaluate --smoke

# 正式实验：6,000 条训练、8 epoch，约 15 秒（MPS）
python -m src.train
python -m src.evaluate
```

常用参数：`--epochs`、`--batch-size`、`--lr`、`--max-len`、`--max-train`、`--device`、`--seed`。
冒烟测试的所有输出文件带 `_smoke` 后缀，不会覆盖正式结果。

## 3. 目录结构

```text
nlp_lab_02/
├── data/cache/              # jieba 分词缓存
├── src/
│   ├── dataset.py           # 清洗、分词、分层抽样、词表、张量化
│   ├── model.py             # TextCNN（2/3/4-gram 多尺度卷积）
│   ├── train.py             # 训练循环、tqdm 监控、metrics_history.csv、checkpoint
│   ├── evaluate.py          # TF-IDF 基线、TextCNN 评估、三张图、Bad Case 导出
│   └── utils.py             # 种子、设备、中文字体、环境日志
├── outputs/
│   ├── checkpoints/         # textcnn.pt（含词表与超参）
│   ├── logs/                # 指标 CSV、运行配置、错误样本
│   └── figures/             # Loss 曲线、指标对比、混淆矩阵
├── reports/lab02_report.md
└── requirements.txt
```

## 4. 方法与指标

| 模块 | 设计 |
| :--- | :--- |
| 预处理 | 去 HTML 标签（如 `<荐书>`）、压缩空白、`jieba` 精确模式分词 |
| 词表 | 训练集词频，`min_freq=2`、`max_size=20000`，实际 14,023 词；`<pad>=0`、`<unk>=1` |
| TF-IDF | 词级 1–2 gram，`min_df=2`、`max_features=50000`、`sublinear_tf=True` |
| 基线分类器 | 逻辑回归（C=1.0，概率阈值 0.5）、LinearSVC（C=1.0，决策阈值 0，非概率输出） |
| TextCNN | Embedding 128 维 + 3 组 100 通道卷积（kernel=2/3/4，无 bias）+ 全局最大池化 + Dropout 0.5 + FC |
| 训练 | Adam，lr=1e-3，batch=64，`max_len=128`，最多 8 epoch，按验证 Macro-F1 保留最佳权重（patience=3） |
| 评估 | Accuracy、Macro-F1、Weighted-F1、ROC-AUC；实体级分类报告与混淆矩阵 |

> `LinearSVC` 的 `decision_function` 输出不是概率，因此以 **0** 为决策边界；
> 错误样本表中的 `score_positive` 对 LR 是概率、对 SVM 是决策分数。

## 5. 输出文件

- `outputs/logs/metrics_history.csv`：每个 epoch 的 `train_loss` / `val_loss` / `val_accuracy` / `val_macro_f1` / 耗时
- `outputs/logs/metrics_summary.csv`：三模型测试集指标与训练耗时
- `outputs/logs/per_class_metrics.csv`：每个模型正/负类的 P / R / F1 / support
- `outputs/logs/errors_best_model.csv`：最佳模型的全部错误样本（文本、真实/预测标签、决策分数）
- `outputs/logs/run_config.json`、`evaluation.json`：环境、超参、数据规模与评估汇总
- `outputs/figures/loss_curve.png`：训练/验证 Loss + 验证 Macro-F1，标注最佳 epoch
- `outputs/figures/metric_comparison.png`：三模型 Accuracy / Macro-F1 / Weighted-F1 分组柱状图
- `outputs/figures/confusion_matrix.png`：最佳模型混淆矩阵（计数 + 行归一化比例）
- `outputs/checkpoints/textcnn.pt`：最佳 TextCNN 权重、词表与 `max_len`

## 6. 主要结果

| 模型 | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC | 训练耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 0.8950 | 0.8950 | 0.8950 | 0.9489 | 0.10 s |
| **TF-IDF + LinearSVC** | **0.9067** | **0.9067** | **0.9067** | **0.9599** | 0.03 s |
| TextCNN | 0.8800 | 0.8795 | 0.8796 | 0.9430 | 7.87 s |

TextCNN 最佳 epoch=7（验证 Macro-F1 0.8825）。详细分析与 Bad Case 见
[`reports/lab02_report.md`](reports/lab02_report.md)。
