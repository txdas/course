"""历史策略（History Policy）：决定"每一步到底把什么发给模型"。

关键设计：策略只生成**发送给模型的视图**，完整消息历史 `agent.messages` 保持不变，
所以轨迹文件始终是完整的，不同策略之间的对比也保持公平。

消息结构：[system, user(任务), (assistant, user)×k]。
为兼容严格要求"user/assistant 交替"的聊天模板（部分小模型如此），
所有策略都**不新增消息**，而是把说明/摘要并入第一条 user 消息（任务描述）。

策略一览：
    full     不处理（基线）
    window   只保留最近 K 步，更早的整步丢弃
    mask     保留全部"动作"，把 K 步之前的命令输出替换成占位符（observation masking）
    summary  K 步之前的内容由模型滚动压缩成工作笔记（会额外调用模型）
"""
from __future__ import annotations

import re

_RC = re.compile(r"<returncode>(-?\d+)</returncode>")


def _split(messages: list[dict]):
    head = messages[:2]  # system + 任务
    body = messages[2:]
    n = len(body) // 2
    pairs = [(body[2 * i], body[2 * i + 1]) for i in range(n)]
    tail = body[2 * n:]  # 正常情况下为空
    return head, pairs, tail


def _flat(pairs):
    return [m for pair in pairs for m in pair]


def _head_with_note(head: list[dict], note: str) -> list[dict]:
    if not note:
        return list(head)
    first = dict(head[1])
    first["content"] = head[1]["content"] + "\n\n" + note
    return [head[0], first]


class FullHistory:
    name = "full"

    def view(self, messages, model=None):
        return list(messages)


class SlidingWindow:
    name = "window"

    def __init__(self, keep_last: int = 6):
        self.keep_last = max(1, keep_last)

    def view(self, messages, model=None):
        head, pairs, tail = _split(messages)
        if len(pairs) <= self.keep_last:
            return list(messages)
        dropped = len(pairs) - self.keep_last
        note = (f"[Note: the first {dropped} steps of this session were omitted to save space. "
                "All changes made so far are still present in the files on disk.]")
        return _head_with_note(head, note) + _flat(pairs[-self.keep_last:]) + tail


class MaskObservations:
    name = "mask"

    def __init__(self, keep_last: int = 4):
        self.keep_last = max(1, keep_last)

    def view(self, messages, model=None):
        head, pairs, tail = _split(messages)
        n = len(pairs)
        out, masked = [], 0
        for i, (a, u) in enumerate(pairs):
            # 只遮蔽"命令输出"类观察；格式错误、门控拒绝等短反馈保持原样
            if i < n - self.keep_last and u["content"].startswith("<returncode>"):
                m = _RC.match(u["content"])
                rc = m.group(1) if m else "?"
                u = {"role": "user",
                     "content": f"<returncode>{rc}</returncode>\n<output>\n[output omitted: {len(u['content'])} chars]\n</output>"}
                masked += 1
            out += [a, u]
        note = ("[Note: outputs of older commands are omitted to save space; re-run a command if you need its output again.]"
                if masked else "")
        return _head_with_note(head, note) + out + tail


SUMMARY_SYSTEM = "You maintain concise working notes for a coding agent."
SUMMARY_USER = """\
Below are the current notes (possibly empty) and a batch of new steps from the agent's session
(each step is the agent's reply followed by the command output).
Update the notes. Keep: files inspected and what they contain, what has been tried and its result,
confirmed facts about the bug, the current hypothesis, remaining TODOs.
At most {words} words. Output ONLY the updated notes.

<current_notes>
{notes}
</current_notes>

<new_steps>
{steps}
</new_steps>"""


class SummaryHistory:
    name = "summary"

    def __init__(self, keep_last: int = 4, chunk: int = 4, words: int = 200, obs_chars: int = 800):
        self.keep_last = max(1, keep_last)
        self.chunk = max(1, chunk)
        self.words = words
        self.obs_chars = obs_chars
        self.summary = ""
        self.done = 0  # 已被摘要覆盖的步数
        self.summary_calls = 0

    def _render(self, pairs) -> str:
        parts = []
        for a, u in pairs:
            obs = u["content"]
            if len(obs) > self.obs_chars:
                obs = obs[: self.obs_chars] + " ...[truncated]"
            parts.append(f"[agent]\n{a['content']}\n[observation]\n{obs}")
        return "\n\n".join(parts)

    def view(self, messages, model=None):
        head, pairs, tail = _split(messages)
        upto = len(pairs) - self.keep_last
        if model is not None and upto - self.done >= self.chunk:
            prompt = SUMMARY_USER.format(words=self.words, notes=self.summary or "(empty)",
                                         steps=self._render(pairs[self.done:upto]))
            try:
                resp = model.query([{"role": "system", "content": SUMMARY_SYSTEM},
                                    {"role": "user", "content": prompt}])
                text = resp["content"].strip()
                if text:  # 摘要失败/为空时保持旧摘要，不推进进度
                    self.summary, self.done = text, upto
                    self.summary_calls += 1
            except Exception:
                pass
        if self.done == 0:
            return list(messages)
        note = (f"[Working notes covering the first {self.done} steps of this session "
                f"(all changes made so far are still present in the files on disk):\n{self.summary}\n]")
        return _head_with_note(head, note) + _flat(pairs[self.done:]) + tail


def make_history(name: str, keep_last: int = 6, chunk: int = 4):
    name = (name or "full").lower()
    if name == "full":
        return FullHistory()
    if name == "window":
        return SlidingWindow(keep_last)
    if name == "mask":
        return MaskObservations(keep_last)
    if name == "summary":
        return SummaryHistory(keep_last, chunk)
    raise ValueError(f"unknown history policy: {name}")
