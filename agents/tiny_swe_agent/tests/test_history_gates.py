"""历史策略与提交门控的单元测试（脚本化模型，不联网）。运行： python tests/test_history_gates.py"""
import shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tiny_swe_agent.agent import Agent, AgentConfig
from tiny_swe_agent.environment import LocalEnvironment
from tiny_swe_agent.history import make_history
from tiny_swe_agent.run import init_git_baseline


class ScriptedModel:
    model_name = "scripted"
    def __init__(self, script):
        self.script, self.i, self.calls = list(script), 0, []
        self.stats = {"n_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    def query(self, messages):
        self.calls.append(messages)
        text = self.script[self.i] if self.i < len(self.script) else "SUMMARY NOTES"
        self.i += 1; self.stats["n_calls"] += 1
        return {"content": text, "finish_reason": "stop"}


def synth(n_steps, obs_len=500):
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]
    for i in range(n_steps):
        msgs.append({"role": "assistant", "content": f"THOUGHT {i}\n```bash\ncmd{i}\n```"})
        msgs.append({"role": "user", "content": f"<returncode>0</returncode>\n<output>\n{'x'*obs_len}{i}\n</output>"})
    return msgs


def alternates(view):
    roles = [m["role"] for m in view]
    return roles[0] == "system" and all(roles[i] != roles[i + 1] for i in range(1, len(roles) - 1))


# ---------- 历史策略 ----------
msgs = synth(10)
v = make_history("full").view(msgs); assert v == msgs

v = make_history("window", 3).view(msgs)
assert alternates(v) and len(v) == 2 + 6, len(v)
assert "first 7 steps" in v[1]["content"] and v[1]["content"].startswith("TASK")
assert v[-1] == msgs[-1] and v[2] == msgs[-6]
assert make_history("window", 20).view(msgs) == msgs          # 步数不足时不改动

v = make_history("mask", 2).view(msgs)
assert alternates(v) and len(v) == len(msgs)                   # 不增不减消息
assert all(v[i] == msgs[i] for i in range(2, len(v), 2))      # 动作(assistant)全部保留
assert "output omitted" in v[3]["content"] and "<returncode>0</returncode>" in v[3]["content"]
assert v[-1] == msgs[-1] and v[-3] == msgs[-3]                # 最近 2 步观察原样
assert sum(map(lambda m: len(m["content"]), v)) < sum(map(lambda m: len(m["content"]), msgs)) / 2
assert msgs[3]["content"].count("x") == 500                   # 原始历史未被修改

fb = [{"role": "user", "content": "Format error: ..."}]
m2 = msgs[:4] + [msgs[4], fb[0]] + msgs[6:]                   # 格式错误反馈不应被遮蔽
assert make_history("mask", 2).view(m2)[5]["content"].startswith("Format error")

sm = ScriptedModel(["NOTES: looked at a.py, bug in line 3"])
pol = make_history("summary", 3, 4)
assert pol.view(synth(6), sm) == synth(6)                     # 6-3=3 < chunk(4)，还不压缩
v = pol.view(synth(8), sm)                                    # 8-3=5 >= 4：压缩前 5 步
assert sm.stats["n_calls"] == 1 and pol.done == 5
assert alternates(v) and len(v) == 2 + 2 * 3 and "NOTES: looked at a.py" in v[1]["content"]
class Boom:
    def query(self, m): raise RuntimeError("down")
p2 = make_history("summary", 3, 4); assert p2.view(synth(8), Boom()) == synth(8)   # 摘要失败不崩溃
print("OK  history policies")

# ---------- 提交门控 ----------
SUBMIT = "THOUGHT: done.\n\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached\n```"
FIX = "sed -i 's|return s\\[n // 2\\]   # BUG.*|return (s[n // 2 - 1] + s[n // 2]) / 2|' calc.py"
def sh(c): return f"THOUGHT: x\n\n```bash\n{c}\n```"

def run_case(script, gates, max_rejects=3, history="full"):
    work = Path(tempfile.mkdtemp()) / "w"
    shutil.copytree(ROOT / "demo", work, ignore=shutil.ignore_patterns("__pycache__"))
    init_git_baseline(str(work))
    model = ScriptedModel(script)
    cfg = AgentConfig(step_limit=15, verbose=False, gates=gates, gate_max_rejects=max_rejects, history=history, history_keep_last=2)
    a = Agent(model, LocalEnvironment(cwd=str(work), timeout=30), cfg)
    status, sub = a.run("fix calc.py")
    return a, status, sub, model

# 1) nonempty：没改文件就提交 → 驳回；之后修复并提交 → 通过
a, st, sub, m = run_case([SUBMIT, sh(FIX), SUBMIT], "nonempty")
assert st == "Submitted" and a.gates.rejects == 1 and m.i == 3
assert "no changes" in a.messages[3]["content"]
# 2) ran_tests：改了但没跑测试 → 驳回；跑测试(管道吞退出码)通过 → 放行
a, st, sub, m = run_case([sh(FIX), SUBMIT, sh("python -m pytest -q 2>&1 | tail -3"), SUBMIT], "nonempty,ran_tests")
assert st == "Submitted" and a.gates.rejects == 1, (st, a.gates.rejects)
assert "not run the tests" in a.messages[5]["content"]
# 3) ran_tests：测试通过后又改了代码 → 驳回("代码在通过后发生变化")
a, st, sub, m = run_case([sh(FIX), sh("python -m pytest -q 2>&1 | tail -3"), sh("echo '# x' >> calc.py"), SUBMIT,
                          sh("python -m pytest -q 2>&1 | tail -3"), SUBMIT], "ran_tests")
assert st == "Submitted" and a.gates.rejects == 1
assert "changed after your last passing" in a.messages[9]["content"]
# 4) ran_tests：跑了测试但失败(管道吞退出码)也不能蒙混
a, st, sub, m = run_case([sh("python -m pytest -q 2>&1 | tail -3"), SUBMIT, sh(FIX), sh("python -m pytest -q 2>&1 | tail -3"), SUBMIT], "ran_tests")
assert st == "Submitted" and a.gates.rejects == 1 and "did not pass" in a.messages[5]["content"]
# 5) harness_tests：由 harness 亲自跑测试，失败则带输出驳回
a, st, sub, m = run_case([sh("echo '# touch' >> calc.py"), SUBMIT, sh(FIX), SUBMIT], "harness_tests")
assert st == "Submitted" and a.gates.rejects == 1 and "test_even" in a.messages[5]["content"]
# 6) 死锁保护：一直驳回，达到上限后放行
a, st, sub, m = run_case([SUBMIT] * 6, "harness_tests", max_rejects=2)
assert st == "Submitted" and a.gates.rejects == 2 and m.i == 3
# 7) 无门控：直接提交成功
a, st, sub, m = run_case([SUBMIT], "")
assert st == "Submitted" and a.gates.rejects == 0 and m.i == 1
# 8) 历史策略与门控联用；完整历史不被遮蔽，ctx_chars 有记录
a, st, sub, m = run_case([sh("ls"), sh("cat calc.py"), sh(FIX), sh("python -m pytest -q 2>&1 | tail -3"), SUBMIT], "nonempty,ran_tests", history="mask")
assert st == "Submitted" and len(a.ctx_chars) == 5 and "output omitted" not in " ".join(x["content"] for x in a.messages)
assert any("output omitted" in x["content"] for x in m.calls[-1])
print("OK  submission gates")
