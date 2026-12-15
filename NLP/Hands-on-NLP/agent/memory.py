# memory.py（上半部分）—— 对话摘要记忆
import os, json, zlib
import numpy as np
from agent import Agent

SUMMARY_PROMPT = (
    "你是对话摘要助手。请把【旧摘要】与【新增对话】合并成一份简短的新摘要（不超过200字）。"
    "保留：用户的目标、明确表达的偏好、已确认的事实（如日期、课程名、分数）、尚未完成的事项。"
    "丢弃：寒暄、重复内容、冗长的工具原始输出。不要记录密钥、密码等敏感信息。只输出摘要正文。"
)

def render_dialog(msgs, tool_clip=200):
    """把消息列表渲染成便于摘要的纯文本；工具的原始输出只保留开头"""
    lines = []
    for m in msgs:
        if m["role"] == "user":
            lines.append(f"用户：{m['content']}")
        elif m["role"] == "assistant":
            if m.get("tool_calls"):
                lines.append("助教调用工具：" + "、".join(tc["function"]["name"] for tc in m["tool_calls"]))
            if m.get("content"):
                lines.append(f"助教：{m['content']}")
        elif m["role"] == "tool":
            lines.append(f"工具结果：{m['content'][:tool_clip]}")
    return "\n".join(lines)

class SummaryMemoryAgent(Agent):
    """在 9.3 的 Agent 上只覆盖一个钩子：裁剪上下文时，先摘要再丢弃"""
    def on_trim(self, dropped):
        prompt = f"【旧摘要】\n{self.summary or '（无）'}\n\n【新增对话】\n{render_dialog(dropped)}"
        try:
            reply = self.backend.chat(
                [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": prompt}], None)
            self.summary = reply.content.strip()
        except Exception:                                    # 摘要失败不能拖垮主流程：降级为粗暴保留一小段
            self.summary = (self.summary + "\n" + render_dialog(dropped))[-300:]

# memory.py（中间部分）—— 向量检索
class HashEmbedder:
    """离线兜底：把相邻两字哈希进固定维度。语义能力很弱，只为在没有模型/网络时也能跑通流程"""
    def __init__(self, dim=512):
        self.dim = dim
    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for j in range(len(t) - 1):
                out[i, zlib.crc32(t[j:j + 2].encode("utf-8")) % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)

def load_embedder():
    try:                                                     # pip install sentence-transformers
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5"))  # 模型名请核实
        class _E:
            def encode(self, texts): return st.encode(texts, normalize_embeddings=True)
        return _E()
    except Exception as e:
        print(f"[提示] 无法加载向量模型（{type(e).__name__}），退回哈希兜底，检索质量会明显下降")
        return HashEmbedder()

class VectorStore:
    def __init__(self, embedder):
        self.embedder, self.items, self.vecs = embedder, [], None
    def add(self, items):                                    # 每项是 dict，至少含 "text"
        new = self.embedder.encode([it["text"] for it in items])
        self.items += items
        self.vecs = new if self.vecs is None else np.vstack([self.vecs, new])
    def search(self, query, top_k=2, min_score=0.0):
        if not self.items:
            return []
        scores = self.vecs @ self.embedder.encode([query])[0]   # 向量已归一化，点积 = 余弦相似度
        order = np.argsort(-scores)[:top_k]
        return [{**self.items[i], "score": round(float(scores[i]), 3)} for i in order if scores[i] >= min_score]

def chunk_text(text, size=200, overlap=40):
    """按字数切块，相邻块有重叠，避免一句话被切断后两边都检索不到"""
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]

def build_course_store(embedder, materials):
    store, items = VectorStore(embedder), []
    for doc in materials:
        items += [{"title": doc["title"], "text": ch} for ch in chunk_text(doc["text"])]
    store.add(items)
    return store

def make_search_tool(store):
    """闭包把 store 绑进工具函数；函数名、参数与 9.2 的同名工具一致，注册时直接覆盖"""
    def search_course_materials(query: str, top_k: int = 2) -> dict:
        hits = store.search(query, top_k)
        return {"results": hits} if hits else {"results": [], "note": "没有找到相关资料"}
    return search_course_materials

# memory.py（下半部分）—— 长期记忆：向量库 + 文件持久化，暴露为两个工具
class LongTermMemory:
    def __init__(self, embedder, path="memory.json"):
        self.path, self.store = path, VectorStore(embedder)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.store.add(json.load(f))
    def save(self, text: str) -> dict:
        self.store.add([{"text": text}])
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([{"text": it["text"]} for it in self.store.items], f, ensure_ascii=False)
        return {"saved": text}
    def recall(self, query: str, top_k: int = 3) -> dict:
        return {"memories": self.store.search(query, top_k)}

MEMORY_SCHEMAS = [
    {"type": "function", "function": {
        "name": "save_memory",
        "description": "保存需要长期记住的信息。仅当用户明确表达了长期偏好或要求你记住某件事时调用；"
                       "不要保存密码、密钥、证件号等敏感信息，也不要保存闲聊。",
        "parameters": {"type": "object",
                       "properties": {"text": {"type": "string", "description": "要记住的一句话事实或偏好"}},
                       "required": ["text"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "recall_memory",
        "description": "回忆与当前问题相关的、此前保存过的用户偏好或事实。",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "想回忆的主题"}},
                       "required": ["query"], "additionalProperties": False}}},
]
