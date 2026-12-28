"""智能体核心：一个 while 循环 + 一份消息历史。

    query   : 把整个历史发给模型，拿到文本回复
    parse   : 用正则从回复里抽出唯一的 ```bash 代码块
    execute : 在环境里执行，把输出包装成 observation 追加到历史
    重复，直到 提交 / 超出步数上限

异常即控制流（与 mini-swe-agent 相同的思路）：
    NonTerminatingException : 把错误信息作为下一条 user 消息反馈给模型，循环继续
    TerminatingException    : 结束循环
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from . import prompts


# ---------- 异常即控制流 ----------
class NonTerminatingException(Exception):
    """可恢复：信息会反馈给模型，让它自己改正。"""


class FormatError(NonTerminatingException):
    pass


class CommandRejected(NonTerminatingException):
    pass


class TerminatingException(Exception):
    """终止循环。"""


class Submitted(TerminatingException):
    pass


class LimitsExceeded(TerminatingException):
    pass


@dataclass
class AgentConfig:
    step_limit: int = 50  # 最多调用模型多少次；0 表示不限制
    max_output_chars: int = 8000  # 单条 observation 的最大长度，超出则中间截断
    confirm: bool = False  # True 时每条命令执行前需要人工确认
    verbose: bool = True


_BASH_BLOCK = re.compile(r"```bash\s*\n(.*?)\n\s*```", re.DOTALL)


class Agent:
    def __init__(self, model, env, config: AgentConfig | None = None, traj_path: str | None = None):
        self.model = model
        self.env = env
        self.config = config or AgentConfig()
        self.traj_path = Path(traj_path) if traj_path else None
        self.messages: list[dict] = []
        self.n_steps = 0
        self.exit_status = ""
        self.submission = ""

    # ---------- 小工具 ----------
    def log(self, *args):
        if self.config.verbose:
            print(*args, flush=True)

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    # ---------- 主循环 ----------
    def run(self, task: str) -> tuple[str, str]:
        self.messages = []
        self.add_message("system", prompts.SYSTEM_PROMPT)
        self.add_message(
            "user",
            prompts.INSTANCE_PROMPT.format(
                task=task,
                timeout=getattr(self.env, "timeout", 60),
                sentinel=prompts.SUBMIT_SENTINEL,
            ),
        )
        try:
            while True:
                try:
                    self.step()
                except NonTerminatingException as e:
                    self.log(f"[feedback to model] {e}")
                    self.add_message("user", str(e))
                except TerminatingException as e:
                    self.exit_status, self.submission = type(e).__name__, str(e)
                    break
                self.save()  # 每步落盘：中途崩溃/Ctrl-C 也能保留轨迹
        except KeyboardInterrupt:
            self.exit_status = "Interrupted"
        finally:
            self.save()
        return self.exit_status, self.submission

    def step(self):
        response = self.query()
        action = self.parse_action(response["content"])
        self.execute_action(action)

    # ---------- 三个阶段 ----------
    def query(self) -> dict:
        if self.config.step_limit and self.n_steps >= self.config.step_limit:
            raise LimitsExceeded(f"step limit {self.config.step_limit} reached")
        response = self.model.query(self.messages)
        self.n_steps += 1
        self.add_message("assistant", response["content"])
        self.log(f"\n===== step {self.n_steps} =====\n{response['content']}")
        return response

    def parse_action(self, content: str) -> str:
        blocks = _BASH_BLOCK.findall(content)
        if len(blocks) != 1:
            raise FormatError(prompts.FORMAT_ERROR_PROMPT.format(n=len(blocks)))
        return blocks[0].strip()

    def execute_action(self, command: str):
        if self.config.confirm:
            ans = input(f"\n执行该命令？[回车=是 / n=拒绝 / 其他文字=作为反馈给模型]\n$ {command}\n> ").strip()
            if ans.lower() == "n":
                raise CommandRejected("Command was not executed (rejected by the user). Try another approach.")
            if ans:
                raise CommandRejected(f"Command was not executed. User feedback: {ans}")

        result = self.env.execute(command)
        output = self.truncate(result["output"])
        self.log(f"--- output (returncode={result['returncode']}) ---\n{self._preview(output)}")

        if result["timed_out"]:
            self.add_message(
                "user",
                prompts.TIMEOUT_PROMPT.format(timeout=getattr(self.env, "timeout", "?"), output=output),
            )
            return

        # 提交判定：输出的第一行等于哨兵。这样 `echo SENTINEL && git diff` 也成立，
        # 哨兵之后的内容就是最终提交物（通常是 patch）。
        lines = result["output"].lstrip().splitlines()
        if lines and lines[0].strip() == prompts.SUBMIT_SENTINEL:
            raise Submitted("\n".join(lines[1:]))

        self.add_message(
            "user",
            prompts.OBSERVATION_PROMPT.format(returncode=result["returncode"], output=output),
        )

    # ---------- 辅助 ----------
    def truncate(self, text: str) -> str:
        """超长输出保留头尾、丢弃中间：报错信息通常在末尾，文件头部也常有用。"""
        limit = self.config.max_output_chars
        if len(text) <= limit:
            return text
        half = limit // 2
        elided = len(text) - 2 * half
        return text[:half] + prompts.TRUNCATION_NOTE.format(n=elided) + text[-half:]

    @staticmethod
    def _preview(text: str, max_lines: int = 15) -> str:
        lines = text.splitlines()
        if len(lines) <= max_lines:
            return text
        return "\n".join(lines[:max_lines]) + f"\n... ({len(lines) - max_lines} more lines)"

    def save(self):
        if not self.traj_path:
            return
        self.traj_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "info": {
                "exit_status": self.exit_status,
                "submission": self.submission,
                "n_steps": self.n_steps,
                "model": getattr(self.model, "model_name", ""),
                "model_stats": getattr(self.model, "stats", {}),
                "config": asdict(self.config),
            },
            "messages": self.messages,
        }
        self.traj_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
