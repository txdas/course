# 实验四：序列生成——基于 Seq2Seq + Attention 的英中机器翻译

基于 Tatoeba cmn-eng 英中句对，从零训练带 **Luong 注意力**的 GRU 编码器-解码器模型，
使用 teacher forcing 与贪心解码，以 **sacreBLEU / chrF** 评估，并分析句级得分分布与
源句长度对翻译质量的影响。

## 1. 环境与数据

- Python 3.12，依赖见 `requirements.txt`
- 运行设备自动检测 `cuda` / `mps` / `cpu`（本机为 Apple Silicon `mps`）
- 数据：`~/data/datasets/cmn-eng/cmn.txt`
  - Tatoeba 英中句对，`英文<TAB>中文`，共 30,979 对
  - 英文最长 32 词，中文最长 44 字（中位 6 词 / 9 字）
  - 中文参考混合简繁（约 27% 含繁体字）

| 划分 | 句对数 | 说明 |
| :--- | ---: | :--- |
| train | 12,008 | 从 15,000 抽样中按源句分组取 80% |
| validation | 1,501 | 10% |
| test | 1,487 | 10%，源句不与训练集重叠 |

## 2. 运行

```bash
cd nlp_lab_04
pip install -r requirements.txt

# 冒烟测试：500 对、2 epoch，约 15 秒
python -m src.train --smoke
python -m src.evaluate --smoke

# 正式实验：15,000 对、12 epoch（早停），约 8 分钟（MPS）
python -m src.train
python -m src.evaluate
```

常用参数：`--epochs`、`--batch-size`、`--lr`、`--emb-dim`、`--hid-dim`、`--dropout`、
`--max-pairs`、`--max-len`、`--device`、`--seed`。冒烟测试输出带 `_smoke` 后缀。

## 3. 目录结构

```text
nlp_lab_04/
├── src/
│   ├── dataset.py        # 加载/抽样/长度过滤、分词、按源句分组划分、词表与 batch
│   ├── model.py          # Encoder、LuongAttention、Decoder、Seq2Seq（训练 + 贪心解码）
│   ├── train.py          # 训练循环、teacher forcing 衰减、tqdm、checkpoint
│   ├── evaluate.py       # 测试集翻译、BLEU/chrF、句级得分与长度关系图
│   └── utils.py
├── outputs/
│   ├── checkpoints/      # seq2seq.pt（权重 + 双语词表 + 配置）
│   ├── logs/             # 训练历史、翻译结果、运行配置
│   └── figures/          # Loss 曲线、句级 BLEU 分布、长度-得分图
├── reports/lab04_report.md
└── requirements.txt
```

## 4. 方法与评估

| 模块 | 设计 |
| :--- | :--- |
| 分词 | 英文小写化后按词/标点切分；中文按字符切分（词表小、OOV 低） |
| 词表 | 训练集词频 `min_freq=2`、上限 8,000；实际 src 2,912 / tgt 2,396，含 `<pad><bos><eos><unk>` |
| 编码器 | Embedding 256 → 单层 GRU 512（`pack_padded_sequence` 处理变长） |
| 注意力 | Luong general：`score = h_t^T W h_s`，对 padding 位置 mask |
| 解码器 | Embedding 256 + 上下文 512 → GRU 512 → `Linear(1280→2396)` |
| 训练 | Adam lr=1e-3，batch=64，交叉熵（ignore pad），梯度裁剪 1.0；teacher forcing 1.0→0.4 线性衰减 |
| 解码 | 批量贪心解码，`max_len=32`，遇 `<eos>` 停止 |
| 指标 | 测试集 Corpus BLEU（`tokenize='zh'`）、chrF、句级 BLEU（`effective_order`）、Exact Match |

> 句级 BLEU 必须使用中文 tokenizer：默认 13a 会按空格切分，中文整句会被当成一个 token，
> 导致几乎全部句子得分为 0。

## 5. 输出文件

- `outputs/logs/metrics_history.csv`：每 epoch 的 train/val loss、验证 BLEU、TF 比例、耗时
- `outputs/logs/translations.csv`：1,487 条测试句的源句、参考、预测、句级 BLEU、源句长度
- `outputs/logs/run_config.json`、`evaluation.json`：环境、超参、数据规模与指标汇总
- `outputs/figures/loss_curve.png`：训练/验证 Loss + 验证 BLEU，标注最佳 epoch
- `outputs/figures/sentence_bleu_hist.png`：句级 BLEU 分布直方图（含均值/中位数/零分率）
- `outputs/figures/length_vs_bleu.png`：源句长度-句级 BLEU 散点与分箱均值
- `outputs/checkpoints/seq2seq.pt`：7,842,140 参数模型权重 + 词表 + 配置

## 6. 主要结果

| 指标 | 数值 |
| :--- | ---: |
| Corpus BLEU | 16.26 |
| chrF | 15.47 |
| 句级 BLEU 均值 / 中位数 | 19.06 / 11.99 |
| 零分率 / Exact Match | 0.5% / 2.6% |
| 短句（≤6 词）BLEU | 23.74 |
| 中句（7–12 词）BLEU | 16.10 |
| 长句（>12 词）BLEU | 9.63 |

最佳 epoch=8（验证 BLEU 16.79），训练约 435 秒；验证 Loss 在第 5 轮达到最低后回升，
呈现明显过拟合。详细分析与 Bad Case 见 [`reports/lab04_report.md`](reports/lab04_report.md)。
