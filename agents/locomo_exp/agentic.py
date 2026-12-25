"""智能体式检索：让模型自己决定查什么、查几次，再作答。

可套在任何 BaseMemoryStore 上（hybrid_rag / extractive_mem / tree_mem ...），只用 store.retrieve(query, top_k)。
两种交互方式：
  - mode="tools"：Ollama 原生工具调用（search_memory 函数）；
  - mode="json" ：不依赖工具调用，让模型每步输出 {"thought","action","query","answer"} 的 JSON。
默认先用问题本身做一次"种子检索"放进上下文，模型再决定是否追加检索；
这样小模型即使一次都不追加，也不会比单次检索基线更差。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from llm_client import CachedOllamaClient
from metrics import score_answer
from schemas import EvalRecord
from stores import estimate_context_tokens, evidence_ids

SYSTEM_RULES = """You answer questions about a long conversation between two people. You cannot see the conversation; you can only search its memory.

How to work:
1. Search with short, specific queries: names, places, objects, activities (2-6 words). Never repeat a query.
2. Results show excerpts with a date and turn ids like D3:5. The date is when it was said; resolve "yesterday" or "last week" relative to it.
3. If something is still missing (another person, another event, a date), search again. For "when" questions, find the event and read its date. For questions about several things, search each one.
4. Stop as soon as you can answer. Give a short phrase in English, no explanation.
5. If the memory does not contain the answer, answer exactly: No information available."""

JSON_PROTOCOL = (
    '\n\nReply with JSON only: {"thought": "<one short sentence>", "action": "search" or "answer", '
    '"query": "<search query, or empty>", "answer": "<final answer, or empty>"}'
)
TOOLS_PROTOCOL = (
    "\n\nTo search, call the search_memory tool. "
    "When you are ready, reply with the final answer as plain text (no tool call)."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": "Search the conversation memory. Returns dated excerpts with turn ids like D3:5.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Short keyword query: names, places, objects, activities."}},
            "required": ["query"],
        },
    },
}]

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["search", "answer"]},
        "query": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["thought", "action", "query", "answer"],
}
ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
ACTION_FORMAT = {"type": "json_schema", "json_schema": {"schema": ACTION_SCHEMA}}
ANSWER_FORMAT = {"type": "json_schema", "json_schema": {"schema": ANSWER_SCHEMA}}


class CachedOllamaToolClient(CachedOllamaClient):
    """在 CachedOllamaClient 之上增加带 tools 的调用，同样按完整请求缓存。"""

    def chat_tools(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        payload = json.dumps(
            {"api": "ollama-native-tools", "model": self.model, "options": self.options,
             "think": self.think, "messages": messages, "tools": tools},
            ensure_ascii=False, sort_keys=True,
        )
        path = self.cache_dir / f"{hashlib.sha256(payload.encode('utf-8')).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

        resp = self.client.chat(model=self.model, messages=messages, tools=tools,
                                think=self.think, options=self.options)
        msg = resp.message
        calls = [
            {"name": c.function.name, "arguments": dict(c.function.arguments or {})}
            for c in (getattr(msg, "tool_calls", None) or [])
        ]
        prompt_tokens = resp.prompt_eval_count if resp.prompt_eval_count is not None else \
            sum(estimate_context_tokens([str(m.get("content", ""))]) for m in messages)
        completion_tokens = resp.eval_count if resp.eval_count is not None else \
            estimate_context_tokens([msg.content or ""])
        result = {
            "content": msg.content or "",
            "tool_calls": calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "done_reason": resp.done_reason,
        }
        if result["content"] or calls:          # 空回复不缓存
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result


def _parse_obj(text: str) -> dict | None:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I).strip()
    cands = [t]
    if "{" in t:
        cands.append(t[t.find("{"): t.rfind("}") + 1])
    for c in cands:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _is_structural(line: str) -> bool:
    s = line.strip()
    return (not s) or s.startswith(("## ", "Extracted facts", "Conversation timeline", "Summary:"))


def _norm_query(q: str) -> str:
    return " ".join(re.sub(r"\W+", " ", q.lower()).split())


@dataclass
class AgentResult:
    answer: str = ""
    queries: list[str] = field(default_factory=list)      # 模型自己发起的检索（不含种子检索）
    observed: list[str] = field(default_factory=list)     # 每次检索展示给模型的文本
    trace: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved_tokens: int = 0
    forced: bool = False       # 是否因预算用尽/上下文过长而被强制作答
    bad_action: int = 0
    premature: int = 0
    done_reason: str = ""


class AgenticReader:
    def __init__(
        self,
        llm,
        *,
        mode: str = "tools",          # tools | json
        max_searches: int = 4,
        top_k: int = 3,               # 每次检索向 store 要多少（chunk / episode 数）
        obs_tokens: int = 1200,       # 每次观察最多展示多少 token
        seed_search: bool = True,
        max_prompt_tokens: int = 6000,
    ) -> None:
        if mode not in ("tools", "json"):
            raise ValueError(f"未知 mode: {mode}")
        self.llm, self.mode = llm, mode
        self.max_searches, self.top_k, self.obs_tokens = max_searches, top_k, obs_tokens
        self.seed_search, self.max_prompt_tokens = seed_search, max_prompt_tokens

    # ------------------------------------------------------------ 检索与观察
    def _search(self, store, query: str, seen: set[str], res: AgentResult) -> str:
        items = store.retrieve(query, top_k=self.top_k)
        fresh: list[str] = []
        for item in items:
            lines = item.split("\n")
            keep = [l for l in lines if _is_structural(l) or l not in seen]
            if any(not _is_structural(l) for l in keep):      # 只剩结构行（标题）就丢弃整块
                fresh.append("\n".join(keep))
        kept, used = [], 0
        for it in fresh:
            cost = estimate_context_tokens([it])
            if kept and used + cost > self.obs_tokens:
                break
            kept.append(it)
            used += cost
        for it in kept:
            seen.update(l for l in it.split("\n") if not _is_structural(l))
        res.retrieved_tokens += used
        res.observed.append("\n".join(kept))
        if not kept:
            return (f'No new results for "{query}". Try different keywords (names, places, objects) '
                    "or answer with what you have.")
        return f'Search results for "{query}":\n' + "\n---\n".join(kept)

    def _obs_msg(self, text: str) -> dict:
        if self.mode == "tools":
            return {"role": "tool", "content": text, "tool_name": "search_memory"}
        return {"role": "user", "content": text}

    def _too_long(self, messages: list[dict]) -> bool:
        return estimate_context_tokens([str(m.get("content", "")) for m in messages]) > self.max_prompt_tokens

    @staticmethod
    def _account(res: AgentResult, resp: dict) -> None:
        res.prompt_tokens += int(resp.get("prompt_tokens", 0))
        res.completion_tokens += int(resp.get("completion_tokens", 0))
        res.done_reason = resp.get("done_reason", "") or res.done_reason

    # ------------------------------------------------------------ 单步决策
    def _step_json(self, messages, force, res) -> tuple[str, str, dict]:
        resp = self.llm.chat(messages, response_format=ANSWER_FORMAT if force else ACTION_FORMAT)
        self._account(res, resp)
        raw = resp["content"]
        msg = {"role": "assistant", "content": raw}
        act = _parse_obj(raw)
        if force:
            if act is None:
                res.bad_action += 1
                return "answer", raw.strip(), msg
            return "answer", str(act.get("answer", "")).strip(), msg
        if act is None:                                   # 不是 JSON：把原文当最终答案
            res.bad_action += 1
            return "answer", raw.strip(), msg
        action = act.get("action")
        if action not in ("search", "answer"):
            action = "search" if str(act.get("query", "")).strip() else "answer"
            res.bad_action += 1
        if action == "search":
            return "search", str(act.get("query", "")).strip(), msg
        return "answer", str(act.get("answer", "")).strip(), msg

    def _step_tools(self, messages, force, res) -> tuple[str, str, dict]:
        resp = self.llm.chat_tools(messages, tools=None if force else TOOLS)
        self._account(res, resp)
        content = (resp.get("content") or "").strip()
        calls = [] if force else (resp.get("tool_calls") or [])
        if calls:
            c = calls[0]                                   # 一步只执行第一个调用
            args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
            if c.get("name") != "search_memory":
                res.bad_action += 1
            q = str(args.get("query") or "").strip()
            msg = {"role": "assistant", "content": content,
                   "tool_calls": [{"function": {"name": "search_memory", "arguments": {"query": q}}}]}
            return "search", q, msg
        return "answer", content, {"role": "assistant", "content": content}

    # ------------------------------------------------------------ 主循环
    def run(self, store, question: str) -> AgentResult:
        res = AgentResult()
        seen: set[str] = set()
        done: set[str] = {_norm_query(question)}
        system = SYSTEM_RULES + (TOOLS_PROTOCOL if self.mode == "tools" else JSON_PROTOCOL)
        system += f"\nYou may search at most {self.max_searches} times."
        user = f"Question: {question}"
        if self.seed_search:
            obs = self._search(store, question, seen, res)
            user += f"\n\nInitial memory search (using the question as the query):\n{obs}"
            res.trace.append({"step": "seed", "query": question, "obs": obs[:400]})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        step_fn = self._step_tools if self.mode == "tools" else self._step_json

        for _ in range(self.max_searches + 4):
            force = len(res.queries) >= self.max_searches or self._too_long(messages)
            kind, text, a_msg = step_fn(messages, force, res)
            if kind == "answer":
                if not force and not self.seed_search and not res.queries and not res.premature:
                    res.premature += 1                     # 没查就答：打回一次
                    messages += [a_msg, {"role": "user", "content": "You must search the memory before answering. Search now."}]
                    res.trace.append({"step": "premature_answer", "text": text[:200]})
                    continue
                res.answer, res.forced = text, force
                res.trace.append({"step": "answer", "text": text[:200], "forced": force})
                return res
            q = text or question
            if "tool_calls" in a_msg:
                a_msg["tool_calls"][0]["function"]["arguments"] = {"query": q}
            norm = _norm_query(q)
            if norm in done:
                obs = "You already searched this. Use different keywords (names, places, objects) or answer now."
            else:
                obs = self._search(store, q, seen, res)
            done.add(norm)
            res.queries.append(q)
            res.trace.append({"step": "search", "query": q, "obs": obs[:400]})
            messages += [a_msg, self._obs_msg(obs)]

        res.answer, res.forced = "No information available", True   # 兜底：循环异常用尽
        res.trace.append({"step": "fallback"})
        return res


def answer_question_agentic(agent: AgenticReader, store, method: str, qa, trace_path: Path | None = None) -> EvalRecord:
    res = agent.run(store, qa.question)
    pred = res.answer.strip()
    if not pred:
        raise RuntimeError("empty response")

    joined = "\n".join(res.observed)
    ids = evidence_ids(qa.evidence)
    recall = (
        sum(bool(re.search(re.escape(e) + r"(?!\d)", joined)) for e in ids) / len(ids) if ids else -1.0
    )
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"method": method, "qid": qa.qid, "question": qa.question, "gold": qa.answer,
                                "pred": pred, "queries": res.queries, "trace": res.trace},
                               ensure_ascii=False) + "\n")
    return EvalRecord(
        qid=qa.qid, conv_id=qa.conv_id, category=qa.category, method=method,
        question=qa.question, gold_answer=qa.answer, pred_answer=pred,
        f1=score_answer(pred, qa.answer, qa.category),
        prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
        total_tokens=res.prompt_tokens + res.completion_tokens,
        retrieved_tokens=res.retrieved_tokens,
        extra={"n_search": len(res.queries), "queries": res.queries, "forced": res.forced,
               "bad_action": res.bad_action, "premature": res.premature},
        evidence_recall=recall, done_reason=res.done_reason,
    )
