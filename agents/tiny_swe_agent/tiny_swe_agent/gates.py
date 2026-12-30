"""提交门控（Submission Gate）：智能体声明"完成"时，harness 先核验，不合格就驳回并给出反馈。

小模型常见的"过早提交"：没改任何文件、改完没跑测试、测试没过就提交。
门控把这些检查从"靠提示词劝说"变成"harness 强制执行"。

    nonempty        工作区必须有改动
    ran_tests       证据型：模型自己跑过测试、结果通过，且之后代码没再变
    harness_tests   执行型：由 harness 亲自运行 test_command，必须通过

为避免死锁（例如测试本身有无关失败），同一次运行里驳回次数达到上限后放行。
注意：harness_tests 只能使用智能体"可见"的测试命令；SWE-bench 的隐藏测试不能用。
"""
from __future__ import annotations

import re

# 常见的测试命令特征
TEST_CMD_RE = re.compile(
    r"pytest|unittest|\btox\b|npm (run )?test|go test|cargo test|make test|python[0-9.]* [^|;&]*test",
    re.I,
)
# 工作区"树哈希"：在一个临时索引里 add -A 后 write-tree。
# 好处：结果只取决于工作区文件内容，与真实索引是否已暂存无关
# （提交命令里的 `git add -A` 会改变暂存状态，用 git status 做指纹会误判）。
# 同时剔除运行测试产生的缓存文件，避免"只跑了测试"被当成有改动。
_TREE_CMD = (
    't=$(mktemp) && cp "$(git rev-parse --git-dir)/index" "$t" 2>/dev/null; '
    "export GIT_INDEX_FILE=$t; "
    "git add -A >/dev/null 2>&1; "
    "git rm -r --cached -q --ignore-unmatch -- '*__pycache__*' '*.pyc' '*.pytest_cache*' >/dev/null 2>&1; "
    'git write-tree 2>/dev/null; rm -f "$t"'
)


def looks_passed(output: str, rc: int) -> bool:
    """从输出判断测试是否通过。`pytest | tail` 会吞掉退出码，所以优先看输出内容。"""
    if "no tests ran" in output:
        return False
    if re.search(r"\b\d+ (failed|errors?)\b|\bFAILED\b|Traceback \(most recent call last\)|^FAIL:|^ERROR:", output, re.M):
        return False
    if re.search(r"\b\d+ passed\b|^OK\b", output, re.M):
        return True
    return rc == 0


def fingerprint(env) -> str:
    """当前工作区的树哈希；不是 git 仓库时返回空串（门控退化为不检测变化）。"""
    return env.execute(_TREE_CMD)["output"].strip()


def has_changes(env) -> bool:
    head = env.execute("git rev-parse 'HEAD^{tree}' 2>/dev/null")["output"].strip()
    cur = fingerprint(env)
    return bool(cur) and cur != head


class Gate:
    name = "gate"

    def on_command(self, agent, command: str, result: dict) -> None:
        """每条普通命令执行后调用，用于收集证据。"""

    def check(self, agent) -> str | None:
        """返回 None 表示放行；返回字符串表示驳回，字符串会作为反馈发给模型。"""
        return None


class NonEmptyGate(Gate):
    name = "nonempty"

    def check(self, agent):
        if has_changes(agent.env):
            return None
        return ("Submission rejected: your working tree has no changes, so there is nothing to submit. "
                "Make the fix first, verify it, then submit again.")


class RanTestsGate(Gate):
    name = "ran_tests"

    def __init__(self):
        self.last = None  # (是否通过, 当时的工作区指纹)

    def on_command(self, agent, command, result):
        if TEST_CMD_RE.search(command):
            self.last = (looks_passed(result["output"], result["returncode"]), fingerprint(agent.env))

    def check(self, agent):
        if self.last is None:
            return ("Submission rejected: you have not run the tests yet. Run the project's tests, "
                    "make sure they pass, then submit again.")
        ok, fp = self.last
        if not ok:
            return ("Submission rejected: your most recent test run did not pass. "
                    "Fix the failures, re-run the tests, then submit again.")
        if fp != fingerprint(agent.env):
            return ("Submission rejected: the code changed after your last passing test run. "
                    "Re-run the tests to confirm they still pass, then submit again.")
        return None


class HarnessTestsGate(Gate):
    name = "harness_tests"

    def __init__(self, test_command: str = "python -m pytest -q"):
        self.test_command = test_command

    def check(self, agent):
        r = agent.env.execute(self.test_command)
        if not r["timed_out"] and looks_passed(r["output"], r["returncode"]):
            return None
        tail = r["output"][-1500:]
        return (f"Submission rejected: the test suite still fails when the harness runs `{self.test_command}`.\n"
                f"<output>\n{tail}\n</output>\nFix the failures, then submit again.")


class GateChain:
    def __init__(self, gates: list[Gate], max_rejects: int = 3):
        self.gates = gates
        self.max_rejects = max_rejects
        self.rejects = 0

    def on_command(self, agent, command, result):
        for g in self.gates:
            g.on_command(agent, command, result)

    def check(self, agent) -> str | None:
        if self.rejects >= self.max_rejects:  # 防死锁：超过上限直接放行
            return None
        for g in self.gates:
            msg = g.check(agent)
            if msg:
                self.rejects += 1
                return msg
        return None


def make_gates(spec: str | list[str] | None, test_command: str = "python -m pytest -q", max_rejects: int = 3) -> GateChain:
    names = [s.strip() for s in (spec.split(",") if isinstance(spec, str) else (spec or [])) if s.strip()]
    gates = []
    for n in names:
        if n in ("none", ""):
            continue
        if n == "nonempty":
            gates.append(NonEmptyGate())
        elif n == "ran_tests":
            gates.append(RanTestsGate())
        elif n == "harness_tests":
            gates.append(HarnessTestsGate(test_command))
        else:
            raise ValueError(f"unknown gate: {n}")
    return GateChain(gates, max_rejects)
