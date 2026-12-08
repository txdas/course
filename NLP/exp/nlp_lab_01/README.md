# 实验一：预训练词向量表示与二维语义空间可视化

使用腾讯 AI Lab 轻量版中文词向量（143,613 词 × 200 维），完成近义词检索、语义类比、
簇内相似度评估，以及 PCA / t-SNE 二维语义空间可视化。

> 按课程要求，本实验直接使用已下载的预训练词向量，不再从零训练 Word2Vec，
> 因此不产生训练 Loss 曲线与模型 checkpoint。

## 1. 环境与模型

- Python 3.12，依赖见 `requirements.txt`
- 预训练模型：`~/data/models/word2vec/light_Tencent_AILab_ChineseEmbedding.bin`
  - 词表 143,613，维度 200，文件约 116 MB
  - 路径配置在 `src/utils.py` 的 `TENCENT_PATH`

## 2. 运行

```bash
cd nlp_lab_01
pip install -r requirements.txt

# 冒烟测试（3 个类别、Top-3，约 5 秒）
python -m src.evaluate --smoke

# 正式实验（12 个类别、Top-5，约 5 秒）
python -m src.evaluate
```

## 3. 目录结构

```text
nlp_lab_01/
├── src/
│   ├── model.py       # 腾讯词向量加载
│   ├── evaluate.py    # 指标计算、CSV 导出、PCA/t-SNE 与评估图
│   ├── wordlists.py   # 12 类 × 10 个可视化词、20 条类比三元组
│   └── utils.py       # 随机种子、环境信息、中文字体
├── outputs/
│   ├── logs/          # 指标 CSV 与运行配置
│   └── figures/       # 语义空间图与评估图
├── reports/
│   └── lab01_report.md
└── requirements.txt
```

## 4. 评估设计

| 指标 | 定义 |
| :--- | :--- |
| Hit@5 | 每个类别取前 5 个词作查询，Top-5 近邻中至少有一个同类词则记 1 |
| Recall@5 | Top-5 命中的同类词数 / min(5, 类别内其他词数) |
| Analogy@1/3 | 20 条 `b - a + c ≈ expected` 三元组中，标准答案进入 Top-1 / Top-3 的比例 |
| 簇内余弦 | 每个类别 10 个词两两余弦相似度的平均值 |
| 可视化 | 12 个通用语义类别、共 120 个词；PCA 与 t-SNE（cosine、perplexity=15、init=pca） |

词表覆盖：国家城市、动物、食物、交通工具、情感、职业、科技、数学、自然、体育、颜色、艺术。
所有词均已确认存在于腾讯轻量版词表。

## 5. 输出文件

- `outputs/logs/metrics_summary.csv`：总体指标
- `outputs/logs/retrieval_by_category.csv`：分类别 Hit@5 / Recall@5
- `outputs/logs/analogy_results.csv`：20 条类比明细（含预测与排名）
- `outputs/logs/analogy_by_relation.csv`：按关系汇总的类比准确率
- `outputs/logs/cluster_similarity.csv`：分类别簇内余弦
- `outputs/logs/similarity_examples.csv`：4 个典型词的 Top-5 近邻
- `outputs/logs/run_config.json`：环境、模型与评估配置
- `outputs/figures/semantic_space_pca.png`、`semantic_space_tsne.png`
- `outputs/figures/topk_similarity_bars.png`
- `outputs/figures/evaluation_overview.png`

冒烟测试输出以 `_smoke` 结尾，正式结果无后缀。

## 6. 主要结果

| 指标 | 数值 |
| :--- | ---: |
| 检索覆盖率 | 1.000 |
| Hit@5 | 0.583 |
| Recall@5 | 0.227 |
| 类比覆盖率 | 1.000 |
| Analogy@1 | 0.500 |
| Analogy@3 | 0.800 |
| 类内平均余弦 | 0.568 |

详细分析与 Bad Case 见 [`reports/lab01_report.md`](reports/lab01_report.md)。
