"""ACI 在 agent 循环里的集成测试：lint 驳回→重试、空输出提示、缺 end_of_edit 的格式错误、与 mask 历史联用。
运行： python tests/test_aci_agent_loop.py"""
import os, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tiny_swe_agent.aci.install import install_tools
from tiny_swe_agent.aci.interface import build_instance_prompt, command_counts
from tiny_swe_agent.agent import Agent, AgentConfig
from tiny_swe_agent.environment import LocalEnvironment
from tiny_swe_agent.run import init_git_baseline


class ScriptedModel:
    model_name = "scripted"
    def __init__(self, script): self.script, self.i, self.stats = list(script), 0, {"n_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    def query(self, messages):
        self.i += 1; self.stats["n_calls"] += 1
        return {"content": self.script[self.i - 1], "finish_reason": "stop"}


def sh(c): return f"THOUGHT: x\n\n```bash\n{c}\n```"


def run(script, **cfg_kw):
    tmp = Path(tempfile.mkdtemp())
    work = tmp / "work"
    shutil.copytree(ROOT / "demo", work, ignore=shutil.ignore_patterns("__pycache__"))
    init_git_baseline(str(work))
    env = LocalEnvironment(cwd=str(work), timeout=30)
    ev = install_tools(tmp / "tools", tmp / "state")
    tools_path = ev.pop("PATH").split(os.pathsep)[0]
    env.env.update({k: v for k, v in ev.items() if not k.startswith("_")})
    env.env["PATH"] = tools_path + os.pathsep + env.env["PATH"]
    env.env["TSA_PYTHON"] = sys.executable
    cfg = AgentConfig(step_limit=20, verbose=False, instance_prompt=build_instance_prompt("aci"),
                      rewrite_edit=True, empty_output_note=True, **cfg_kw)
    a = Agent(ScriptedModel(script), env, cfg)
    status, sub = a.run("fix calc.py")
    return a, status, sub, work


BAD = "edit 8:8\n    return (s[n // 2 - 1] +\nend_of_edit"                       # 语法错误
GOOD = "edit 8:8\n    return (s[n // 2 - 1] + s[n // 2]) / 2\nend_of_edit"     # 正确修复
script = [
    sh("open calc.py"),
    sh("true"),                                   # 成功且无输出 → 应收到明确提示
    sh("edit 8:8\n    return 1"),                 # 缺 end_of_edit → 格式错误
    sh(BAD),                                      # lint 驳回
    sh(GOOD),
    sh("python -m pytest -q 2>&1 | tail -3"),
    sh("submit"),
]
a, status, sub, work = run(script, history="mask", history_keep_last=3)
users = [m["content"] for m in a.messages if m["role"] == "user"][1:]
assert status == "Submitted", status
assert any("Your command ran successfully and did not produce any output." in u for u in users)
assert any(u.startswith("Format error") and "end_of_edit" in u for u in users)
rej = [u for u in users if "introduced new syntax error" in u]
assert len(rej) == 1 and "NOT been applied" in rej[0]
assert "(s[n // 2 - 1] + s[n // 2]) / 2" in (work / "calc.py").read_text()      # 坏编辑没写进去，好编辑写进去了
assert "+ s[n // 2]) / 2" in sub                                               # submit 输出的 patch 包含修复
cc = command_counts(a.messages)
assert cc["open"] == 1 and cc["edit"] == 3 and cc["submit"] == 1 and cc["bash"] == 2, cc   # true + pytest 计为 bash
assert any("output omitted" in m["content"] for m in a.history.view(a.messages)), "mask:3 应折叠早期输出"
print("OK  ACI agent loop：lint 驳回后重试、空输出提示、格式错误反馈、命令统计")

# 关闭 lint 的对照：同样的坏编辑会被直接写进文件（论文"无 lint"消融要观察的现象）
import tiny_swe_agent.aci.install as inst
tmp = Path(tempfile.mkdtemp()); work = tmp / "w"; shutil.copytree(ROOT / "demo", work); init_git_baseline(str(work))
env = LocalEnvironment(cwd=str(work), timeout=30)
ev = inst.install_tools(tmp / "t", tmp / "s", lint=False); p = ev.pop("PATH").split(os.pathsep)[0]
env.env.update({k: v for k, v in ev.items() if not k.startswith("_")}); env.env["PATH"] = p + os.pathsep + env.env["PATH"]; env.env["TSA_PYTHON"] = sys.executable
a2 = Agent(ScriptedModel([sh("open calc.py"), sh(BAD), sh("submit")]), env,
           AgentConfig(step_limit=10, verbose=False, instance_prompt=build_instance_prompt("aci"), rewrite_edit=True, empty_output_note=True))
a2.run("x")
assert "(s[n // 2 - 1] +\n" in (work / "calc.py").read_text()
print("OK  无 lint：坏编辑被写入文件")
