"""记忆管理器 + 由它维护的记忆库 store（自包含；训练脚本 train_manager.py 复用这里的部件）。

本模块包含记忆管理所需的全部部件：记忆库、操作解析与应用、管理器提示词、管理器后端
（原文照搬 / Ollama 零样本 / 本地 HF + LoRA），以及 ManagedMemoryStore。
训练和推理共用同一套提示词、解析与操作语义，避免训练-推理不一致。
torch / transformers / peft 只在 HFManager 与 load_hf 里惰性导入，不用本地模型时无需安装。

建库：对每个窗口，检索最相似的已有记忆 → 管理器输出 ADD/UPDATE/DELETE/NOOP → 应用到记忆库。
查询：BM25 检索记忆条目，按时间顺序输出，每条带出处 id。
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from retrieval import BM25Index
from schemas import Turn
from stores import BaseMemoryStore
from timeutil import fmt_date, parse_session_date, resolve_time

try:
    from tqdm import tqdm
except ImportError:  # 没装 tqdm 时退化为普通迭代
    tqdm = None  # type: ignore[assignment]

logger = logging.getLogger("locomo_exp")

MAX_OPS = 6
MAX_TEXT_CHARS = 1200      # 单条记忆最长字符数（留足空间给"原文照搬"基线）

MANAGER_SYSTEM = """You maintain a long-term memory bank about a conversation between two people.
You receive existing memory entries (each has an id) and new messages with their date.
Decide how to update the memory. Output one operation per line, nothing else:
ADD: <one self-contained fact in English; use full names, no pronouns; keep concrete details; if a message says "yesterday" or "last week", keep that phrase>
UPDATE <id>: <the rewritten entry that merges the old entry with the new information>
DELETE <id>
NOOP

Rules:
- Only use information stated in the new messages.
- Prefer UPDATE over ADD when the new messages extend or refine an existing entry. DELETE only when an entry is clearly contradicted.
- Do not repeat what is already in memory. If nothing is worth remembering, output NOOP.
- At most 4 operations.

Example
Existing memory:
[2] [3 May 2023] Ann adopted a dog named Rex.
New messages:
[D2:1] Ann: We also got a second dog yesterday, a puppy called Luna!
[D2:2] Bob: Congrats!
Operations:
UPDATE 2: Ann adopted a dog named Rex and, yesterday, a second dog named Luna."""


# ---------------------------------------------------------------- 日期标注与条目格式
_REL_RE = re.compile(
    r"\b((?:the )?day before yesterday|yesterday|tomorrow|tonight|today|"
    r"(?:last|next|this) (?:week|weekend|month|year)|"
    r"(?:last|next) (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|a couple of|a few) (?:day|week|month|year)s? ago)\b",
    re.I,
)


def annotate_dates(text: str, base) -> str:
    """给相对时间短语追加按会话日期换算的绝对日期，例如 'yesterday (7 May 2023)'。

    这是环境侧的确定性后处理：小模型做日期算术不可靠，这部分不让它去学。
    """
    if base is None:
        return text

    def repl(m: re.Match) -> str:
        if m.string[m.end(): m.end() + 2] == " (":      # 已经带了括号说明，不重复添加
            return m.group(0)
        r = resolve_time(m.group(0), base)
        return f"{m.group(0)} ({r})" if r else m.group(0)

    return _REL_RE.sub(repl, text)


def fmt_entry(e: dict) -> str:
    return f"[{e['date']}] {e['text']}"


# ---------------------------------------------------------------- 记忆库
class MemoryBank:
    def __init__(self, entries: list[dict] | None = None) -> None:
        self.entries: dict[int, dict] = {}
        self._next = 0
        for e in entries or []:
            self.entries[int(e["id"])] = {**e, "id": int(e["id"]), "refs": list(e.get("refs", []))}
            self._next = max(self._next, int(e["id"]) + 1)
        self._bm25: BM25Index | None = None
        self._ids: list[int] = []

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, text: str, date: str, refs: list[str]) -> int:
        i, self._next = self._next, self._next + 1
        self.entries[i] = {"id": i, "text": text, "date": date, "refs": list(refs)}
        self._bm25 = None
        return i

    def update(self, i: int, text: str, refs: list[str]) -> bool:
        e = self.entries.get(i)
        if e is None:
            return False
        e["text"] = text
        e["refs"] = list(dict.fromkeys(e["refs"] + list(refs)))
        self._bm25 = None
        return True

    def delete(self, i: int) -> bool:
        if self.entries.pop(i, None) is None:
            return False
        self._bm25 = None
        return True

    def snapshot(self) -> list[dict]:
        return [{**self.entries[i], "refs": list(self.entries[i]["refs"])} for i in sorted(self.entries)]

    def search(self, query: str, k: int) -> list[dict]:
        if not self.entries:
            return []
        if self._bm25 is None:
            self._ids = sorted(self.entries)
            self._bm25 = BM25Index([fmt_entry(self.entries[i]) for i in self._ids])
        s = self._bm25.scores(query)
        order = sorted(range(len(s)), key=lambda j: (-s[j], j))[:k]
        return [self.entries[self._ids[j]] for j in order if s[j] > 0]


# ---------------------------------------------------------------- 操作解析与应用
_ADD = re.compile(r"^(?:[-*]\s*)?ADD\s*:\s*(.+)$", re.I)
_UPD = re.compile(r"^(?:[-*]\s*)?UPDATE\s*\[?(\d+)\]?\s*:\s*(.+)$", re.I)
_DEL = re.compile(r"^(?:[-*]\s*)?DELETE\s*\[?(\d+)\]?\s*$", re.I)
_NOOP = re.compile(r"^(?:[-*]\s*)?NOOP\b.*$", re.I)


@dataclass
class ParsedOps:
    ops: list[dict] = field(default_factory=list)
    junk: int = 0          # 不符合格式的行数
    noop: bool = False
    truncated: int = 0     # 超过 MAX_OPS 被丢弃的操作数

    @property
    def ok(self) -> bool:
        return bool(self.ops) or self.noop


def parse_ops(text: str) -> ParsedOps:
    p = ParsedOps()
    for raw in re.sub(r"```[a-z]*", "", text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _ADD.match(line):
            op = {"op": "ADD", "text": m.group(1).strip()}
        elif m := _UPD.match(line):
            op = {"op": "UPDATE", "id": int(m.group(1)), "text": m.group(2).strip()}
        elif m := _DEL.match(line):
            op = {"op": "DELETE", "id": int(m.group(1))}
        elif _NOOP.match(line):
            p.noop = True
            continue
        else:
            p.junk += 1
            continue
        if len(p.ops) >= MAX_OPS:
            p.truncated += 1
            continue
        p.ops.append(op)
    return p


def apply_ops(bank: MemoryBank, parsed: ParsedOps, *, window_ids: list[str], date: str, base,
              resolve_dates: bool = True, max_chars: int = MAX_TEXT_CHARS) -> Counter:
    st: Counter = Counter()
    for op in parsed.ops:
        kind = op["op"]
        if kind in ("ADD", "UPDATE"):
            text = " ".join(op["text"].split())[:max_chars]
            if len(text) < 8:
                st["bad_op"] += 1
                continue
            if resolve_dates:
                text = annotate_dates(text, base)
            if kind == "ADD":
                bank.add(text, date, window_ids)
            elif not bank.update(op["id"], text, window_ids):
                st["bad_ref"] += 1
                continue
            st["add" if kind == "ADD" else "update"] += 1
            st["added_chars"] += len(text)
        elif bank.delete(op["id"]):
            st["delete"] += 1
        else:
            st["bad_ref"] += 1
    return st


# ---------------------------------------------------------------- 提示词与窗口
def make_windows(turns: list[Turn], size: int) -> list[list[Turn]]:
    out: list[list[Turn]] = []
    i = 0
    while i < len(turns):
        j = i
        while j < len(turns) and turns[j].session_id == turns[i].session_id:
            j += 1
        out.extend(turns[a: min(a + size, j)] for a in range(i, j, size))
        i = j
    return out


def turn_dicts(window: list[Turn]) -> list[dict]:
    return [{"dia_id": t.dia_id, "speaker": t.speaker, "text": t.text} for t in window]


def build_manager_messages(window: list[dict], timestamp: str, similar: list[dict]) -> list[dict]:
    if similar:
        mem = "\n".join(
            f"[{e['id']}] [{e['date']}] {e['text'] if len(e['text']) <= 400 else e['text'][:400] + '...'}"
            for e in similar
        )
    else:
        mem = "(none)"
    msgs = "\n".join(f"[{t['dia_id']}] {t['speaker']}: {t['text']}" for t in window)
    user = (f"Session date: {timestamp or 'unknown'}\n"
            f"Existing memory entries (most similar to the new messages):\n{mem}\n\n"
            f"New messages:\n{msgs}\n\nOperations:")
    return [{"role": "system", "content": MANAGER_SYSTEM}, {"role": "user", "content": user}]


def window_messages(bank: MemoryBank, window: list[Turn], k_sim: int) -> list[dict]:
    similar = bank.search(" ".join(t.text for t in window), k_sim)
    return build_manager_messages(turn_dicts(window), window[0].timestamp, similar)


def apply_completion(bank: MemoryBank, completion: str, window: list[Turn], resolve_dates: bool = True):
    parsed = parse_ops(completion)
    base = parse_session_date(window[0].timestamp)
    date = fmt_date(base) if base else window[0].timestamp
    st = apply_ops(bank, parsed, window_ids=[t.dia_id for t in window if t.dia_id], date=date,
                   base=base, resolve_dates=resolve_dates)
    return parsed, st


# ---------------------------------------------------------------- 管理器后端
def verbatim_completion(window: list[dict]) -> str:
    return "ADD: " + " | ".join(f"{t['speaker']}: {t['text']}" for t in window)


class VerbatimManager:
    """基线：把每个窗口原文整段 ADD 进记忆库（不做任何整理）。"""
    name = "verbatim"

    def generate(self, messages: list[dict], window: list[Turn] | None = None) -> str:
        return verbatim_completion(turn_dicts(window))


class OllamaManager:
    """用 Ollama 里的模型零样本充当管理器（同一提示词、同一解析）。"""

    def __init__(self, llm) -> None:
        self.llm = llm
        self.name = "ollama-" + re.sub(r"[^\w.-]", "-", str(getattr(llm, "model", "llm")))

    def generate(self, messages: list[dict], window: list[Turn] | None = None) -> str:
        return self.llm.chat(messages)["content"]


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_hf(model_name: str, device: str | None = None, dtype=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or default_device()
    if dtype is None:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    elif isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:                                   # 旧版 transformers 用 torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    return model.to(device), tok, device


def render_prompt(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class HFManager:
    """用本地 HF 模型（可选 LoRA 适配器）做贪心解码的管理器。"""

    def __init__(self, model_name: str, adapter: str | None = None, device: str | None = None,
                 dtype=None, max_new_tokens: int = 160) -> None:
        model, tok, device = load_hf(model_name, device, dtype)
        tag = Path(model_name).name
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            f = Path(adapter) / "adapter_model.safetensors"
            tag += f"+{Path(adapter).name}-{int(f.stat().st_mtime) if f.exists() else 0}"
        self._init(model, tok, device, "hf-" + re.sub(r"[^\w.+-]", "-", tag), max_new_tokens)

    def _init(self, model, tok, device, name, max_new_tokens) -> None:
        self.model, self.tok, self.device, self.name = model.eval(), tok, device, name
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_objects(cls, model, tok, device: str, name: str = "hf-custom", max_new_tokens: int = 160) -> "HFManager":
        self = object.__new__(cls)
        self._init(model, tok, device, name, max_new_tokens)
        return self

    def generate(self, messages: list[dict], window: list[Turn] | None = None) -> str:
        import torch
        ids = self.tok(render_prompt(self.tok, messages), return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                      repetition_penalty=1.0, max_new_tokens=self.max_new_tokens, pad_token_id=pad)
        return self.tok.decode(out[0, ids.size(1):], skip_special_tokens=True)


# ---------------------------------------------------------------- 由管理器维护的 store
class ManagedMemoryStore(BaseMemoryStore):
    """manager 需有 name 属性和 generate(messages, window) -> str。

    fallback_verbatim=True 时，管理器输出无法解析为任何操作的窗口会退化为原文 ADD，
    避免格式失败直接丢信息；这类窗口数会记在 stats["fallback"]，评测时应一并报告。
    entries_per_k：retrieve 返回的条数 = top_k * entries_per_k。
    """

    def __init__(self, cache_root: str | Path, *, manager, window: int = 6, k_sim: int = 5,
                 resolve_dates: bool = True, fallback_verbatim: bool = True, entries_per_k: int = 1) -> None:
        name = re.sub(r"[^\w.+-]", "-", getattr(manager, "name", "manager"))
        super().__init__(cache_root,
                         config_tag=f"managed_{name}_w{window}_k{k_sim}_d{int(resolve_dates)}_f{int(fallback_verbatim)}_v1")
        self.manager, self.window, self.k_sim = manager, window, k_sim
        self.resolve_dates, self.fallback_verbatim, self.entries_per_k = resolve_dates, fallback_verbatim, entries_per_k
        self.bank = MemoryBank()
        self.stats: Counter = Counter()

    def _ingest(self, conv_id: str, turns: list[Turn]) -> None:
        self.bank, self.stats = MemoryBank(), Counter()
        windows = make_windows(turns, self.window)
        it = tqdm(windows, desc=f"manager[{conv_id}]", unit="win") if tqdm is not None else windows
        for w in it:
            messages = window_messages(self.bank, w, self.k_sim)
            parsed, st = apply_completion(self.bank, self.manager.generate(messages, w), w, self.resolve_dates)
            self.stats["windows"] += 1
            if not parsed.ok:
                self.stats["invalid"] += 1
                if self.fallback_verbatim:
                    self.stats["fallback"] += 1
                    apply_completion(self.bank, VerbatimManager().generate(messages, w), w, self.resolve_dates)
            elif parsed.noop and not parsed.ops:
                self.stats["noop_windows"] += 1
            self.stats.update({k: v for k, v in st.items() if k != "added_chars"})
        self.stats["entries"] = len(self.bank)
        logger.info("[%s] 记忆管理完成：%s", conv_id, dict(self.stats))

    def _dump_state(self) -> dict:
        return {"entries": self.bank.snapshot(), "stats": dict(self.stats)}

    def _load_state(self, state: dict) -> None:
        self.bank = MemoryBank(state["entries"])
        self.stats = Counter(state.get("stats", {}))

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        hits = self.bank.search(query, max(1, top_k * self.entries_per_k))
        if not hits:
            return []
        lines = [f"- [{e['date']}] {e['text']} (ref: {','.join(e['refs'])})" for e in sorted(hits, key=lambda e: e["id"])]
        return ["Memory entries (chronological):\n" + "\n".join(lines)]
