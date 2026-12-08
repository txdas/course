# 纯 Python 版 NMT（`nmt_lab` + `run_nmt.py`）

把 `1.4 机器翻译.ipynb` 拆成可读、可复现的模块。数据路径、词表特殊符号、
GRU + Bahdanau 注意力与 Transformer 两种模型都与 notebook 保持一致，
但修掉了 notebook 中会让训练「看起来在跑、实际学不到东西」的几处问题。

> 旧的 `README_pure_python.md` 描述的是单文件版 `nmt_pure_python.py`，该文件已不在本目录中；
> 现在请以本文件和 `run_nmt.py` 为准。

## 1. 目录结构

```
run_nmt.py                 # 命令行入口：train / translate / attention
nmt_lab/
├── config.py              # Config（所有超参）、设备推断、随机种子
├── text.py                # 英文规范化、jieba 分词、Vocab
├── data.py                # TSV 读取、长度过滤、切分、collate（tgt_in / tgt_out）
├── metrics.py             # 语料级 BLEU（clipped precision + BP）
├── decode.py              # 统一贪心解码 + 单句翻译
├── evaluate.py            # 验证 loss、BLEU、随机样例
├── checkpoint.py          # build_model / 保存与加载（权重+词表+配置）
├── visualize.py           # 注意力热图
├── train.py               # 训练循环（tqdm ETA、warmup+cosine、最佳权重）
└── models/
    ├── seq2seq.py         # Encoder(GRU) + BahdanauAttention + AttnDecoder
    └── transformer.py     # Pre-LN Transformer + 位置编码
```

## 2. 快速开始

```bash
pip install torch jieba opencc tqdm matplotlib

# 训练 Transformer（默认 auto 设备：cuda -> mps -> cpu）
python run_nmt.py train --model transformer --epochs 20

# 训练 GRU + Attention 基线
python run_nmt.py train --model seq2seq --epochs 15 --hidden-size 128

# 翻译（省略 --text 则从 stdin 逐行读取）
python run_nmt.py translate --ckpt checkpoints/transformer_best.pt --text "i love you ."

# 注意力热图（GRU 版 = Bahdanau 权重；Transformer 版 = 最后一层交叉注意力）
python run_nmt.py attention --ckpt checkpoints/transformer_best.pt \
    --text "they made me really angry ." --out attention.png
```

冒烟测试（CPU 一分钟内，只验证管线通顺）：

```bash
python run_nmt.py train --model transformer --limit 400 --epochs 1 \
    --batch-size 32 --device cpu --eval-subset 20 --ckpt-dir /tmp/nmt_ckpt
```

训练时进度条由 `tqdm` 提供，形如：

```
transformer epoch 03/20:  62%|██████▏   | 812/1300 [00:41<00:24, 19.8batch/s, loss=3.5120, lr=4.21e-04]
                                                                   ^^^^^^^^ 预估剩余时间
```

每个 epoch 结束会打印 train/val loss、当前 lr、BLEU 与耗时，并把曲线数据写到
`checkpoints/history_{model}.json`；只有 val loss 创新低时才覆盖 `{model}_best.pt`。

## 3. 与 notebook 的差异（都是会影响结果的修正）

| 位置 | notebook | 本实现 |
|---|---|---|
| GRU teacher forcing | 第 i 步解码后喂 `tgt_in[:, i]`，整体错开一帧 | 喂 `tgt_in[:, i+1]` |
| 学习率调度 | 在 batch 内 `scheduler.step()`，`T_max=50` 实际只覆盖 50 个 batch | 按 step 的 warmup + cosine，`total_steps = epochs × steps_per_epoch` |
| 长度常量 | `MAX_LENGTH=10`、`max_len=20`、`range(10)` 三套 | 统一 `Config.max_len`，位置编码/因果掩码自动 `max_len+2` |
| mask 类型 | `.to(torch.float)` 兼容旧 MPS | bool（`True`=屏蔽） |
| Transformer 解码 | 漏传 `memory_key_padding_mask` | 已补上，避免注意编码器 `<pad>` |
| 设备 | `evaluate()` 用全局 `device`，与 `model.to("cpu")` 冲突 | 张量跟随模型所在设备，`load_checkpoint` 统一推断 |
| 词表 | 用全量数据构建（含验证集） | 只用训练集构建 |
| 评估 | 随机抽样肉眼检查 | 验证 loss + 语料级 BLEU + 最佳权重 |
| 注意力 | padding 位置也参与 softmax；Transformer 的 `generate()` 返回 `attentions=None` | 源端 padding 被 mask；两种模型都能画热图（见 4.1） |
| 损失/输出 | 两套解码器分别用 log_softmax+NLL、logits+CE | 统一输出 logits + `CrossEntropyLoss(ignore_index=PAD)` |

## 4. Transformer 稳定化清单

`models/transformer.py` 中每条改动都对应一个具体的不稳定来源：

1. **Pre-LN**（`norm_first=True`）：LayerNorm 前置，残差直通，小数据下梯度更好；
2. **GELU**：比 ReLU 平滑；
3. **embedding × sqrt(d_model) + N(0, 0.02) 初始化**：notebook 默认 N(0,1) 初始化会让
   输入方差过大，训练初期 loss 剧烈震荡；
4. **bool mask + `memory_key_padding_mask`**：消除旧版 float mask 的弃用警告，并让解码器
   忽略编码器 padding；
5. **预计算因果掩码 buffer**：前向只做切片，避免每步新建张量；
6. **AdamW + 参数分组**：bias / LayerNorm 不做 weight decay；
7. **warmup + cosine**（`--warmup-ratio` / `--min-lr-ratio`）：Transformer 的标准做法；
8. **label smoothing 0.1 + 梯度裁剪 1.0**；
9. **logits 直接配 CrossEntropyLoss**：不做双重 softmax。

### 4.1 注意力热图（Transformer 也能画）

`nn.Transformer` 内部调用 `F.multi_head_attention_forward(..., need_weights=False)`，
从外部拿不到权重，所以 notebook 的 Transformer 版只能返回 `attentions=None`。
本实现的取法：

1. `_EncoderLayer` / `_AttentionDecoderLayer` **继承** PyTorch 的同名层，
   显式重写 Pre-LN 前向（与 PyTorch 逐行等价，已用同一份权重对照验证到 `4e-06` 量级）；
2. 在最后一层解码器的交叉注意力上按需打开 `need_weights=True`，
   得到 `[B, T_tgt, T_src]` 的权重，并对 `nhead` 个 head 求平均；
3. 由 `capture_attention` 开关控制：训练 / 算 BLEU 时走普通路径，不付额外开销，
   只有 `translate --show-attention` 和 `attention` 子命令才打开。

子模块命名与 `nn.Transformer` 完全一致（`transformer.decoder.layers.*.multihead_attn`），
因此**改动前训练好的 `transformer_best.pt` 可以直接加载**，无需重新训练。

```bash
python run_nmt.py attention --ckpt checkpoints/transformer_best.pt \
    --text "they made me really angry ." --out attention_tf.png
# attention = 最后一层解码器交叉注意力（8 个 head 的平均），形状 (1, 7, 7)
```

热图的横轴是源句 token（末尾补 `<eos>`），纵轴是已生成的目标 token；
颜色越亮表示生成该词时越关注该源词。想看单个 head 的对齐差异，
把 `_cross_attention` 里的 `average_attn_weights=True` 改为 `False`，
此时返回 `[B*nhead, T, S]`，再按 `head` 索引即可（可作为实验任务 F 的扩展）。

## 5. 维度速查

| 张量 | 形状 |
|---|---|
| `src` | `[B, m]` |
| `tgt_in` | `[B, n]` = `[<sos>] + y` |
| `tgt_out` | `[B, n]` = `y + [<eos>]` |
| GRU `encoder_outputs` | `[B, m, H]` |
| GRU `hidden` | `[1, B, H]` |
| Bahdanau `weights` | `[B, 1, m]`（在 `m` 上 softmax） |
| GRU `context` | `[B, 1, H]` |
| GRU 输入 | `[B, 1, 2H]` |
| Transformer `tgt_mask` | `[n, n]`，上三角为 True |
| Transformer 交叉注意力（画图用） | `[B, n, m]`（head 维已平均） |
| `*_key_padding_mask` | `[B, L]`，True 表示忽略 |
| `logits` | `[B, n, V_tgt]` |

## 6. 常见问题

**Q：loss 下降到 3 左右但译文全是「我 是 是 是」。**
A：数据量/轮数不够，先 `--limit 20000 --epochs 20`；若仍如此，检查 `collate_batch`
里的 one-step offset 是否被改动。

**Q：BLEU-4 一直是 0。**
A：短句上 4-gram 精确率极苛刻，先看 `p1/p2`；或增大 `--eval-subset`。

**Q：MPS 报算子不支持。**
A：先 `--device cpu` 验证逻辑，再定位后端限制；本实现的 mask 已全部用 bool。

**Q：想改中文粒度（字级）。**
A：把 `text.tokenize_zh` 改成 `list(to_simplified(text))`，词表、长度过滤与 BLEU 口径会同步变化。
