"""ChnSentiCorp 数据加载：清洗、jieba 分词（带缓存）、分层抽样、词表与张量化。"""
import json
import re
import warnings

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .utils import CACHE_DIR, DATA_DIR

warnings.filterwarnings("ignore", message=".*pkg_resources.*")

PAD_ID, UNK_ID = 0, 1
LABEL_NAMES = {0: "负面", 1: "正面"}
SPLIT_FILES = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test.csv",
}

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """去掉 HTML 标签（如 <荐书>）并压缩空白。"""
    text = _TAG_RE.sub(" ", str(text))
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> list:
    """jieba 精确模式分词，丢弃空白 token。"""
    import jieba

    return [t for t in jieba.lcut(text) if t.strip()]


def load_split(split: str, use_cache: bool = True) -> pd.DataFrame:
    """读取一个划分，返回 text / label / tokens 三列。分词结果缓存到 data/cache。"""
    df = pd.read_csv(DATA_DIR / SPLIT_FILES[split])
    df["text"] = df["text"].map(clean_text)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    cache_file = CACHE_DIR / f"chnsenticorp_{split}.json"
    if use_cache and cache_file.exists():
        tokens = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(tokens) != len(df):
            tokens = None
    else:
        tokens = None

    if tokens is None:
        tokens = [tokenize(t) for t in tqdm(df["text"], desc=f"分词[{split}]", leave=False)]
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")

    df["tokens"] = tokens
    return df


def subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """按标签分层抽样，保证正负类比例不变。"""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    frac = n / len(df)
    parts = [
        g.sample(n=max(1, round(len(g) * frac)), random_state=seed)
        for _, g in df.groupby("label")
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_vocab(token_lists, max_size: int = 20000, min_freq: int = 2) -> dict:
    """按词频构建词表，0=<pad>，1=<unk>。"""
    from collections import Counter

    counter = Counter(t for tokens in token_lists for t in tokens)
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for word, freq in counter.most_common():
        if freq < min_freq or len(vocab) >= max_size:
            break
        vocab[word] = len(vocab)
    return vocab


def encode(tokens, vocab: dict, max_len: int) -> list:
    ids = [vocab.get(t, UNK_ID) for t in tokens[:max_len]]
    return ids + [PAD_ID] * (max_len - len(ids))


class TextDataset(Dataset):
    def __init__(self, token_lists, labels, vocab: dict, max_len: int):
        self.ids = [encode(t, vocab, max_len) for t in token_lists]
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.ids[idx], dtype=torch.long), torch.tensor(
            self.labels[idx], dtype=torch.long
        )


def make_loader(df: pd.DataFrame, vocab: dict, max_len: int, batch_size: int, shuffle: bool):
    dataset = TextDataset(df["tokens"], df["label"], vocab, max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )
