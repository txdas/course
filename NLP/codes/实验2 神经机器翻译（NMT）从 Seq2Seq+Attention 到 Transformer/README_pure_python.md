# 配套纯 Python 实现说明（`nmt_pure_python.py`）

> 对应实验：`实验指导书.md` / `1.4 机器翻译.ipynb`
> 依赖：`torch>=2.0`、`jieba`、`opencc`（可选，缺失时跳过繁简转换）、`matplotlib`（仅画图）

---

## 1. 为什么不直接用 notebook

notebook 适合**演示**，不适合**复现**。`nmt_pure_python.py` 做了这些工程化约束：

| 问题（notebook） | 本实现 |
|---|---|
| 第 1 单元就用 `nn`/`device`，但定义在后面 | 模块顶层导入，设备由 `resolve_device()` 统一推断 |
| `MAX_LENGTH=10`、`max_len=20`、`range(10)` 混用 | 单一 `Config.max_len`，位置编码上限自动 `max_len+8` |
| `scheduler.step()` 在 batch 内调用（`T_max=50` 失效） | 移到 epoch 末尾，每个 epoch 打印当前 lr |
| `DecoderRNN` 用 `log_softmax`+`NLLLoss`，`AttnDecoderRNN` 用 logits+`CrossEntropyLoss` | 统一输出 logits + `CrossEntropyLoss(ignore_index=PAD)` |
| mask 用 `float` 规避 MPS 算子 | 用 bool 语义（PyTorch ≥2.0 推荐），`True`=屏蔽 |
| 评估时全局 `device` 与 `model.to("cpu")` 冲突 | 推理张量全部跟随 `Config.device` |
| 只有随机抽样人工查看 | 验证集 loss + 语料级 BLEU + 束搜索 + 注意力热图 |
| 词表、数据、模型全在全局作用域 | `Config` + checkpoint 自带词表与超参，可复现 |

---

## 2. 快速开始

```bash
# 环境
pip install torch jieba opencc matplotlib

# 训练（GRU + Bahdanau 注意力）
python nmt_pure_python.py train --model seq2seq --epochs 15

# 训练（Transformer）
python nmt_pure_python.py train --model transformer --epochs 20 --d-model 256 --nhead 8

# 翻译（贪心）
python nmt_pure_python.py translate --ckpt checkpoints/seq2seq_best.pt \
    --text "i love you ."

# 翻译（束搜索 beam=3）
python nmt_pure_python.py translate --ckpt checkpoints/seq2seq_best.pt \
    --text "i love you ." --beam 3

# 注意力热图
python nmt_pure_python.py attention --ckpt checkpoints/seq2seq_best.pt \
    --text "they made me really angry ." --out attention.png

# 验证集 BLEU
python nmt_pure_python.py eval --ckpt checkpoints/seq2seq_best.pt --subset 500
```

在 Apple Silicon 上默认会选 `mps`；如需强制 CPU 加 `--device cpu`。

### 快速冒烟测试（1–2 分钟，CPU 可跑）

```bash
python nmt_pure_python.py train --model seq2seq --limit 1500 --epochs 2 \
    --batch-size 64 --device cpu --ckpt-dir /tmp/nmt_ckpt
```

预期输出量级（仅用于确认管线通顺，不代表模型效果）：

```
过滤后可用句对: 1500 / 1500
词表: src=819 tgt=991 训练/验证=1350/150
可训练参数: 639,711
epoch 01 | tf=1.00 | train_loss=5.77 | lr=5.50e-04 | val_loss=4.68 | BLEU-4=0.0000 *best
epoch 02 | tf=1.00 | train_loss=4.48 | lr=1.00e-04 | val_loss=4.44 | BLEU-4=0.0000 *best
```

---

## 3. 命令行参数

### 通用

| 参数 | 说明 |
|---|---|
| `--device {auto,cpu,cuda,mps}` | 默认 `auto` |
| `--seed` | 随机种子（数据切分/打乱），默认 42 |

### `train`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data` | `~/data/datasets/cmn-eng/cmn.txt` | TSV，英文\t中文 |
| `--model {seq2seq,transformer}` | `seq2seq` | |
| `--limit` | 0（全部） | 最多读取多少句对，调试用 |
| `--max-len` | 10 | 过滤长度（token 数，不含 `<eos>`） |
| `--src-vocab-size` / `--tgt-vocab-size` | 7000 / 14000 | 词表上限 |
| `--batch-size` | 64 | 按长度排序后分批，实际 pad 很少 |
| `--epochs` | 10 | |
| `--lr` | 1e-3 | AdamW；Cosine 衰减到 `lr*0.1` |
| `--hidden-size` | 128 | GRU 维度 |
| `--d-model` / `--nhead` | 128 / 8 | 必须整除 |
| `--enc-layers` / `--dec-layers` | 2 / 3 | Transformer 层数 |
| `--dropout` | 0.1 | |
| `--tf-ratio-end` | 1.0 | teacher forcing 线性衰减终点；设 0.5 即 scheduled sampling |
| `--eval-every` | 1 | 每几个 epoch 做一次验证 + BLEU |
| `--ckpt-dir` | `checkpoints` | 保存 `{model}_best.pt` |

### `translate`

| 参数 | 说明 |
|---|---|
| `--ckpt` | 必填，最佳权重 |
| `--text` | 单句；省略则从 stdin 逐行读取 |
| `--beam` | >1 启用束搜索（长度归一化，`length_penalty=0.6`） |
| `--max-len` | 0 表示用 `checkpoint.max_len + 5` |

### `attention` / `eval`

- `attention`：仅 `seq2seq` 可用（Transformer 需自行取 `MultiheadAttention` 权重，见指导书任务 B 的说明）；
- `eval`：`--split {train,val}`、`--subset N`，输出 BLEU-1…BLEU-4 与前 5 条样例。

---

## 4. 代码结构导览（自上而下即数据流）

```
文本预处理      normalize_en / tokenize_en / _tokenize_zh
                read_pairs（TSV）→ build_vocab（<pad>=0,<sos>=1,<eos>=2,<unk>=3）
数据            PairDataset（缓存 token ids）→ make_batches（按长度排序）
                collate：src / tgt_in=[SOS]+t / tgt_out=t+[EOS]
模型 1          Encoder(GRU) → BahdanauAttention → AttnDecoder(GRU, 输入 2H)
                Seq2SeqNMT.forward = prepare + decode（逐 token，含 teacher forcing）
模型 2          TransformerNMT：PositionalEncoding + nn.Transformer
                causal_mask（上三角 True）+ padding_mask（True=忽略）
统一解码接口    prepare / reorder / step_logits  → greedy_decode / beam_search
评估            corpus_bleu（clipped precision + brevity penalty）
训练            train()：CE(label_smoothing) + clip_grad_norm + epoch 级 Cosine
```

**关键维度（GRU 版，务必能自己推）**

| 张量 | 形状 |
|---|---|
| `src` | `[B, m]` |
| `encoder outputs` | `[B, m, H]` |
| `hidden` | `[1, B, H]` |
| attention `query` | `[B, 1, H]` |
| attention `weights` | `[B, m]`（在 `m` 上 softmax） |
| `context` | `[B, 1, H]` |
| GRU 输入 | `[B, 1, 2H]` = cat(emb, context) |
| `logits` | `[B, T, V_tgt]` |

---

## 5. 与实验任务的对应关系

| 指导书任务 | 命令 / 代码位置 |
|---|---|
| A 跑通基线 | `train --model seq2seq --epochs 5`，对照 notebook 参数 |
| B 注意力可视化 | `attention --ckpt ... --text "..." --out attention.png` |
| C BLEU 评估 | `eval --ckpt ... --subset 500`；`corpus_bleu()` 可单独 import 自测 |
| D 对比实验 | 分别训练 `seq2seq` / `transformer`，比 `val_loss` 与 `BLEU-4` |
| E 排错演练 | 修改 `collate`（去掉 `<sos>`）、`ignore_index`、softmax 维度、`clip_grad_norm` 逐项复现 |
| F 创新改进 | `--beam 5` 已实现；BPE、双向编码器、back-translation 可在此文件上扩展 |

### BLEU 自测

```python
from nmt_pure_python import corpus_bleu
hyp = list(range(10))          # 用整数序列模拟 token id
ref = list(range(10))
print(corpus_bleu([hyp], [ref]))   # 完全一致 → BLEU-4 = 1.0
```

> 注意：`corpus_bleu` 接收的是 **token 序列**（中文为 jieba 分词结果，英文为空格切分结果），
> 与 `nltk.translate.bleu_score.corpus_bleu` 的 token 化口径保持一致才能对齐数值。

---

## 6. 常见问题

**Q：loss 降到 3 以下但译文全是「我 。」**
A：数据量太小或训练轮数不够；先 `--limit 20000 --epochs 20`。若仍如此，检查 `collate` 的 one-step offset，以及 `ignore_index=PAD` 是否被误改为 `-100`。

**Q：`BLEU-4` 一直是 0，但句子看着还行**
A：4-gram 精确率对短句极苛刻。先看 `BLEU-1/BLEU-2`；或改用 `--subset` 更大的验证集、加 BPE 子词。

**Q：MPS 上报 mask / 算子不支持**
A：`--device cpu` 先验证逻辑正确，再定位是否为算子后端限制；本实现已统一用 bool mask。

**Q：训练特别慢**
A：`make_batches` 已按长度排序；若仍慢，减小 `--src-vocab-size/--tgt-vocab-size`（输出层是主要开销），或降低 `--d-model`。

**Q：想换字级中文分词**
A：把 `_tokenize_zh` 的返回值改为 `list(_t2s(text))` 即可，词表规模、长度过滤、BLEU 口径会同步变化，属正常现象。
