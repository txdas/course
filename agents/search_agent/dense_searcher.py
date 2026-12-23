import glob
import json
import pickle
import threading
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from pyserini.search.lucene import LuceneSearcher

TASK = "Given a web search query, retrieve relevant passages that answer the query"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_shard(path):
    """兼容两种常见的 pickle 布局：(reps, docids) 元组，或 {'embeddings','docids'} 字典。
    只加载你信任来源的 pickle。"""
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        reps, ids = obj["embeddings"], obj["docids"]
    else:
        reps, ids = obj[0], obj[1]
    reps = torch.as_tensor(reps).float()
    ids = [str(i) for i in ids]
    assert reps.shape[0] == len(ids), f"{path}: 向量数 {reps.shape[0]} 与 docid 数 {len(ids)} 不一致"
    return reps, ids


class DenseSearcher:
    def __init__(self, index_glob, doc_store_path,
                 model_name="Qwen/Qwen3-Embedding-0.6B", query_max_len=512, device=None):
        paths = sorted(glob.glob(index_glob))
        if not paths:
            raise FileNotFoundError(f"没有匹配到向量索引文件: {index_glob}")
        reps_list, self.docids = [], []
        for p in paths:
            r, ids = _load_shard(p)
            reps_list.append(r)
            self.docids.extend(ids)
        self.device = device or pick_device()
        self.reps = torch.cat(reps_list).to(self.device)           # [N, 1024]，约 400MB
        print(f"[dense] 载入 {len(paths)} 个分片，共 {len(self.docids)} 篇，设备 {self.device}")

        self.query_max_len = query_max_len
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()

        self.docs = LuceneSearcher(doc_store_path)                 # 复用 BM25 索引里存的原文
        self.lock = threading.Lock()

    @torch.no_grad()
    def encode_query(self, query):
        text = f"Instruct: {TASK}\nQuery:{query}"
        batch = self.tok([text], max_length=self.query_max_len, truncation=True,
                         padding=True, return_tensors="pt").to(self.device)
        last = self.model(**batch).last_hidden_state[:, -1]        # 左填充，最后一位即末 token
        return F.normalize(last.float(), dim=-1)[0]

    def _text(self, docid):
        d = self.docs.doc(docid)
        raw = d.raw() if d is not None else ""
        try:
            return json.loads(raw).get("contents", raw)            # 键名请先 print(raw) 核对
        except Exception:
            return raw

    def search(self, query, k=5):
        with self.lock:
            q = self.encode_query(query)
            top = torch.topk(self.reps @ q, k)                     # 向量已归一化，内积即余弦
        return [{"docid": self.docids[i], "score": s, "text": self._text(self.docids[i])}
                for s, i in zip(top.values.tolist(), top.indices.tolist())]
