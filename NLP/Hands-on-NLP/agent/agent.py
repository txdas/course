# agent.py —— 可复用的智能体循环：工具注册、消息管理、循环控制、轨迹日志
import json, time
from collections import Counter
from dataclasses import dataclass
from jsonschema import validate, ValidationError


@dataclass
class AgentResult:
    answer: str
    status: str        # finished / max_steps / timeout / repeated
    steps: int
    elapsed: float


class Agent:
    def __init__(self, backend, system_prompt, max_steps=6, timeout_s=60.0,
                 max_repeat=2, max_chars=6000, max_tool_chars=1500, verbose=True):
        self.backend, self.system_prompt = backend, system_prompt
        self.max_steps, self.timeout_s = max_steps, timeout_s
        self.max_repeat = max_repeat            # 同一调用超过这个次数就警告，再多一次就强制停止
        self.max_chars, self.max_tool_chars = max_chars, max_tool_chars
        self.verbose = verbose
        self.tools, self.schemas = {}, []       # 工具表：name -> (函数, 参数Schema)；以及传给模型的描述
        self.summary = ""                       # 被裁掉的旧对话的摘要（9.4 节使用）
        self.messages = [{"role": "system", "content": system_prompt}]
        self.trace, self._t0, self._cur = [], time.time(), None
        self.listener = None

    # ---------- 工具注册 ----------
    def register(self, func, schema):
        name = schema["function"]["name"]
        self.tools[name] = (func, schema["function"]["parameters"])
        self.schemas = [s for s in self.schemas if s["function"]["name"] != name] + [schema]

    def register_all(self, funcs: dict, schemas: list):
        for s in schemas:
            self.register(funcs[s["function"]["name"]], s)

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.summary, self.trace = "", []

        # ---------- 主循环 ----------
        def run(self, user_input: str) -> AgentResult:
            self._t0 = time.time()
            self._cur = {"role": "user", "content": user_input}
            self.messages.append(self._cur)
            seen = Counter()                                         # 本次提问内各调用出现的次数

            for step in range(1, self.max_steps + 1):
                if time.time() - self._t0 > self.timeout_s:          # 注意：只能在两步之间检查超时
                    return self._end(step - 1, "timeout", "（处理超时，已停止。）")
                self._prepare()
                reply = self.backend.chat(self.messages, self.schemas or None)

                if reply.parse_error:                                # 本地模型输出了坏掉的调用格式
                    self._log(step, "format_error", detail=reply.parse_error)
                    self.messages.append({"role": "assistant", "content": reply.content})
                    self.messages.append({"role": "user", "content": "你上一步的工具调用格式不正确，请严格按要求重新输出。"})
                    continue

                if not reply.tool_calls:                             # 终止条件：没有调用意图 = 最终回答（或向用户追问）
                    self.messages.append({"role": "assistant", "content": reply.content})
                    self._log(step, "final", text=reply.content)
                    return self._end(step, "finished", reply.content)

                self.messages.append({
                    "role": "assistant", "content": reply.content,
                    "tool_calls": [{"id": c.id, "type": "function",
                                    "function": {"name": c.name, "arguments": c.arguments}}
                                   for c in reply.tool_calls]})
                stop = False
                for c in reply.tool_calls:
                    key = (c.name, self._canon(c.arguments))
                    seen[key] += 1
                    if seen[key] > self.max_repeat + 1:
                        stop = True
                    if seen[key] > self.max_repeat:                  # 重复调用：不再执行，只回填警告
                        result = json.dumps({"error": "你已用完全相同的参数调用过该工具多次，结果不会改变。"
                                                      "请换一种做法，或根据已有信息回答，或向用户说明做不到。"},
                                            ensure_ascii=False)
                    else:
                        result = self._execute(c.name, c.arguments)
                    self._log(step, "tool", name=c.name, args=c.arguments, result=result)
                    self.messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
                if stop:
                    return self._end(step, "repeated", "（检测到重复调用，已停止。）")

            return self._end(self.max_steps, "max_steps", "（达到最大步数，任务未完成，请缩小问题范围。）")

        def _execute(self, name, arguments):
            def err(m): return json.dumps({"error": m}, ensure_ascii=False)
            if name not in self.tools:
                return err(f"不存在名为 {name} 的工具，可用工具：{list(self.tools)}")
            func, params = self.tools[name]
            try:
                args = json.loads(arguments or "{}")
                validate(args, params)
                out = json.dumps(func(**args), ensure_ascii=False, default=str)
            except json.JSONDecodeError as e:
                return err(f"参数不是合法 JSON：{e}")
            except ValidationError as e:
                return err(f"参数校验失败：{e.message}")
            except Exception as e:
                return err(f"工具执行异常：{type(e).__name__}: {e}")
            if len(out) > self.max_tool_chars:                       # 工具输出过长会迅速撑爆上下文
                out = out[:self.max_tool_chars] + "…（输出过长，已截断）"
            return out

        # ---------- 上下文管理 ----------
        def _size(self):
            return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", []), ensure_ascii=False))
                        for m in self.messages)

        def _prepare(self):
            """每次调用模型前：把摘要并入系统提示，并在超长时按"整轮对话"为单位裁掉最旧的部分"""
            self.messages[0]["content"] = self.system_prompt + (
                f"\n\n【此前对话摘要】\n{self.summary}" if self.summary else "")
            while self._size() > self.max_chars:
                cur = next(i for i, m in enumerate(self.messages) if m is self._cur)   # 当前提问的位置，绝不能裁掉
                starts = [i for i, m in enumerate(self.messages) if m["role"] == "user" and i <= cur]
                if len(starts) < 2:
                    break                                            # 只剩当前这一轮了，不能再裁
                dropped = self.messages[1:starts[1]]                 # 从系统消息之后，到第二个 user 之前
                del self.messages[1:starts[1]]                       # 在 user 消息处切开，不会留下孤立的 tool 消息
                self._log(0, "trim", dropped=len(dropped))
                self.on_trim(dropped)

        def on_trim(self, dropped):
            """默认直接丢弃。9.4 的子类会先把被裁掉的内容压缩成摘要"""

        # ---------- 轨迹日志 ----------
        @staticmethod
        def _canon(arguments):
            try:
                return json.dumps(json.loads(arguments or "{}"), sort_keys=True, ensure_ascii=False)
            except json.JSONDecodeError:
                return arguments

        def _log(self, step, kind, **info):
            rec = {"step": step, "kind": kind, "t": round(time.time() - self._t0, 2), **info}
            self.trace.append(rec)
            if self.verbose:
                body = "  ".join(f"{k}={str(v)[:90]}" for k, v in info.items())
                print(f"[step {step}] {kind:<12} {body}")

            if self.listener:
                        self.listener(rec)

        def _end(self, steps, status, answer):
            if status != "finished":
                self._log(steps, status)
                self.messages.append({"role": "assistant", "content": answer})
            return AgentResult(answer, status, steps, round(time.time() - self._t0, 2))
