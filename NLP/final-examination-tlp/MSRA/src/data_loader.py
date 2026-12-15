import os
from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizerFast
from labels import ID2LABEL, LABEL2ID, b_to_i_label
import urllib.request


DEFAULT_REMOTE_FILES = {
    "train.txt": "https://raw.githubusercontent.com/OYE93/Chinese-NLP-Corpus/master/NER/MSRA/msra_train_bio",
    "test.txt": "https://raw.githubusercontent.com/OYE93/Chinese-NLP-Corpus/master/NER/MSRA/msra_test_bio",
}


def read_bio_file(file_path: str) -> list[dict]:
    """读取标准 BIO 格式文本（每行：字符<空白>标签，空行分隔句子）。"""
    samples = []
    tokens, ner_tags = [], []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    samples.append({"tokens": tokens, "ner_tags": ner_tags})
                    tokens, ner_tags = [], []
                continue
            parts = line.split()
            if len(parts) >= 1:
                char = parts[0]
                tag = parts[-1] if len(parts) >= 2 else "O"
                tokens.append(char)
                ner_tags.append(LABEL2ID.get(tag, LABEL2ID["O"]))
    if tokens:
        samples.append({"tokens": tokens, "ner_tags": ner_tags})
    return samples


def _download_bio_files(cache_dir: str) -> bool:
    """下载原始 BIO 文件到本地目录；成功返回 True，网络不可达返回 False。"""
    os.makedirs(cache_dir, exist_ok=True)
    try:
        for filename, url in DEFAULT_REMOTE_FILES.items():
            target_path = os.path.join(cache_dir, filename)
            if not os.path.exists(target_path):
                urllib.request.urlretrieve(url, target_path)
        return os.path.exists(os.path.join(cache_dir, "train.txt"))
    except Exception as exc:
        print(f"[警告] 自动下载 MSRA BIO 文件失败: {exc}")
        return False


def _build_dict_from_dir(data_dir: str) -> DatasetDict:
    train_data = read_bio_file(os.path.join(data_dir, "train.txt"))
    test_path = os.path.join(data_dir, "test.txt")
    eval_data = read_bio_file(test_path) if os.path.exists(test_path) else train_data[-2000:]
    return DatasetDict({
        "train": Dataset.from_list(train_data),
        "validation": Dataset.from_list(eval_data),
    })


def load_msra_dataset(
    local_dir: str | None = None,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
):
    """加载 MSRA 数据集，避免触发已废弃的 msra_ner.py 数据集脚本。"""
    local_dir = os.path.abspath(os.path.expanduser(local_dir)) if local_dir else None
    if local_dir and os.path.exists(os.path.join(local_dir, "train.txt")):
        ds = _build_dict_from_dir(local_dir)
    else:
        try:
            ds = load_dataset(
                "parquet",
                data_files={
                    "train": "hf://datasets/levow/msra_ner@refs/convert/parquet/default/train/*.parquet",
                    "validation": "hf://datasets/levow/msra_ner@refs/convert/parquet/default/test/*.parquet",
                },
            )
        except Exception:
            fallback_dir = os.path.join("data", "msra_raw")
            if _download_bio_files(fallback_dir):
                ds = _build_dict_from_dir(fallback_dir)
            else:
                raise RuntimeError(
                    "无法通过 Parquet 或网络自动获取 MSRA 数据集。"
                    "请准备本地 BIO 格式的 train.txt 与 test.txt，并通过 --local_data_dir <目录路径> 传入。"
                )

    train_ds = ds["train"]
    eval_ds = ds["validation"]
    if max_train_samples:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    if max_eval_samples:
        eval_ds = eval_ds.select(range(min(max_eval_samples, len(eval_ds))))
    return train_ds, eval_ds


def read_bio_file(file_path: str) -> list[dict]:
    """读取标准 BIO 格式文本（每行：字符<空白>标签，空行分隔句子）。"""
    samples = []
    tokens, ner_tags = [], []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    samples.append({"tokens": tokens, "ner_tags": ner_tags})
                    tokens, ner_tags = [], []
                continue
            parts = line.split()
            if len(parts) >= 2:
                char, tag = parts[0], parts[-1]
                tokens.append(char)
                ner_tags.append(LABEL2ID.get(tag, LABEL2ID["O"]))
    if tokens:
        samples.append({"tokens": tokens, "ner_tags": ner_tags})
    return samples



def tokenize_and_align_labels(examples, tokenizer: PreTrainedTokenizerFast, max_length: int = 256):
    """
    使用 word_ids() 将原始 tokens 的 BIO 标签对齐到子词序列。
    - 特殊 token ([CLS], [SEP], [PAD]): word_id is None -> label = -100
    - 词/字首子词 (word_idx != prev_word_idx): label = 原始标签 ID
    - 词/字后续子词 (word_idx == prev_word_idx): label = B->I 转换后的标签 ID
    """
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=max_length,
        is_split_into_words=True,
        padding="max_length",
    )

    aligned_labels = []
    for i, label_seq in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        # 兼容部分数据集 ner_tags 为字符串标签的情况
        norm_tags = [
            LABEL2ID[t] if isinstance(t, str) else int(t)
            for t in label_seq
        ]

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx < len(norm_tags):
                orig_label_str = ID2LABEL[norm_tags[word_idx]]
                if word_idx != previous_word_idx:
                    label_ids.append(LABEL2ID[orig_label_str])
                else:
                    label_ids.append(LABEL2ID[b_to_i_label(orig_label_str)])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx

        aligned_labels.append(label_ids)

    tokenized_inputs["labels"] = aligned_labels
    return tokenized_inputs


def decode_predictions_to_word_level(
    predictions: list[list[int]],
    raw_examples,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int = 256,
):
    """
    将模型预测的 token 级 label_id 序列还原为与原始 tokens 等长的 BIO 标签序列，
    供 seqeval 计算严格实体级 P / R / F1。
    """
    true_label_seqs = []
    pred_label_seqs = []

    raw_tokens_batch = [
        [str(tok) for tok in seq] if seq else ["[UNK]"]
        for seq in raw_examples["tokens"]
    ]
    raw_tags_batch = raw_examples["ner_tags"]

    for idx in range(len(raw_tokens_batch)):
        raw_tokens = raw_tokens_batch[idx]
        raw_tags = [
            t if isinstance(t, str) else ID2LABEL[int(t)]
            for t in raw_tags_batch[idx]
        ]

        # 逐条编码并获取 word_ids，规避整批传入时的异常元素干扰
        encoded = tokenizer(
            raw_tokens,
            truncation=True,
            max_length=max_length,
            is_split_into_words=True,
            padding="max_length",
        )
        word_ids = encoded.word_ids(batch_index=0)
        pred_ids = predictions[idx]

        aligned_preds_by_word = {}
        for token_idx, word_idx in enumerate(word_ids):
            if word_idx is None or word_idx >= len(raw_tokens) or token_idx >= len(pred_ids):
                continue
            if word_idx not in aligned_preds_by_word:
                aligned_preds_by_word[word_idx] = ID2LABEL[int(pred_ids[token_idx])]

        word_level_preds = [
            aligned_preds_by_word.get(w_i, "O")
            for w_i in range(len(raw_tokens))
        ]

        true_label_seqs.append(raw_tags)
        pred_label_seqs.append(word_level_preds)

    return true_label_seqs, pred_label_seqs
