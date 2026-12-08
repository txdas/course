# nlp

自然语言处理动手实践笔记，以 Jupyter Notebook 为主要载体，涵盖词向量语义聚类、文本分类、序列标注与命名实体识别、Transformer 从零实现、PEFT / LoRA 微调，以及 Qwen2.5 的 SFT + DPO 对齐全流程。

## 环境要求

- Python 3.12（见 `.python-version`）
- [uv](https://docs.astral.sh/uv/)

若尚未安装 uv，首次安装命令：

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

也可通过包管理器安装：`brew install uv`（macOS）、`pipx install uv`。安装完成后新开终端执行 `uv --version` 验证。

依赖已在 `pyproject.toml` 中声明：`torch`、`transformers`、`datasets`、`peft`、`trl`、`gensim`、`scikit-learn`、`pytorch-crf`、`seqeval`、`sacrebleu`、`numpy`、`pandas`、`matplotlib`、`seaborn`、`tqdm`，开发依赖含 `ipykernel`。包索引默认使用清华 TUNA 镜像。

## 首次运行

```bash
uv sync
```

该命令会创建项目虚拟环境 `.venv` 并安装全部依赖。

接着注册项目内核（只需执行一次），把 `.venv` 中的 Python 注册为 Jupyter 内核：

```bash
uv run python -m ipykernel install --user --name nlp --display-name "Python (nlp)"
```

## 启动 Jupyter Lab

```bash
uv run --with jupyter jupyter lab
```

启动后请在内核选择器中选择 **Python (nlp)**（其解释器为当前目录的 `.venv/bin/python`），不要使用 Lab 默认提供的其它内核，否则会找不到 `torch`、`transformers` 等依赖。

## 目录结构

```
.
├── pyproject.toml          # 项目依赖与配置
├── uv.lock                 # 锁定版本
├── main.py                 # 占位入口
├── Hands-on-NLP/           # 课堂教学 Notebook 与公共配置
│   ├── config.py           # 路径与 HuggingFace 环境变量配置
│   ├── 01.word2vec_clustering.ipynb
│   ├── NLP02.text_classification_exercise.ipynb
│   ├── NLP03.中文命名实体识别.ipynb
│   ├── 03sequence_labeling_exercise.ipynb
│   ├── NLP04.transformer_exercise.ipynb
│   ├── 04.transformer_exercise.ipynb
│   ├── NLP05. PETT_LORA_exercise.ipynb
│   ├── 05.PETT_LORA_exercise.ipynb
│   └── NLP06.qwen2.5_sft_dpo_exercise.ipynb
└── exp/                    # 课程实验（独立工程化目录）
    ├── agent.md            # 实验体系与工程规范大纲
    └── nlp_lab_01/         # 实验一：词向量表示与语义空间可视化
        ├── src/            # model / evaluate / wordlists / utils
        ├── outputs/        # logs 与 figures
        ├── reports/        # 实验报告
        └── requirements.txt
```

## Notebook 内容概览

| Notebook | 内容 |
| :--- | :--- |
| `01.word2vec_clustering.ipynb` | 加载腾讯 AI Lab 预训练词向量，K-Means 聚类 + t-SNE 降维，绘制带包围圈的语义聚类图 |
| `NLP02.text_classification_exercise.ipynb` | 文本分类四路对比：TF-IDF + LR、词向量平均、TextCNN、BERT 微调 |
| `NLP03.中文命名实体识别.ipynb` | 中文 NER：BiLSTM+CRF 与 Transformer+CRF |
| `03sequence_labeling_exercise.ipynb` | 序列标注练习：BIO 体系、BiLSTM、BiLSTM-CRF、BERT Token Classification |
| `NLP04.transformer_exercise.ipynb` | 从零实现 Transformer 机器翻译（Multi30k），含 Mask、标签平滑、Warmup、Beam Search 与 BLEU |
| `NLP05. PETT_LORA_exercise.ipynb` | PEFT / LoRA 微调练习：数据集载入、替换模型头、预训练与随机初始化 BERT 对比 |
| `NLP06.qwen2.5_sft_dpo_exercise.ipynb` | Qwen2.5-0.5B 的 LoRA SFT + DPO 对齐，以及 Base / SFT / DPO 三模型对照评测 |

## 备注

- `config.py` 必须在 `import transformers` / `import datasets` 之前导入，它负责设置 `HF_ENDPOINT`（默认 `https://hf-mirror.com`）与 `HF_HOME`。
- 模型与训练产物默认保存到 `~/data/models/qwen2.5-0.5b/`，可用环境变量 `LLM_MODEL_DIR` 覆盖；HuggingFace 缓存默认在 `~/.cache/huggingface`，可用 `HF_HOME` 覆盖。
- 部分 Notebook 依赖外部预训练模型或数据集（腾讯词向量、Multi30k、Qwen2.5、alpaca-zh、UltraFeedback-chinese），首次运行会自动下载或需手动准备，请以对应 Notebook 内的说明为准。
- 训练类 Notebook 在 CPU 上耗时较长，建议优先使用 CUDA 或 Apple Silicon（MPS），并按章节顺序阅读、逐步运行。
- `exp/nlp_lab_01` 是课程实验的工程化示例子目录，拥有独立的 `requirements.txt` 与运行方式，详见其自身 `README.md`。
