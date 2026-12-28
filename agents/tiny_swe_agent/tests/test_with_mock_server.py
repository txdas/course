"""不依赖真实模型的端到端测试：起一个脚本化的假 OpenAI 服务，走完整的 HTTP 路径。
运行： python tests/test_with_mock_server.py
"""
import json, shutil, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tiny_swe_agent.agent import Agent, AgentConfig
from tiny_swe_agent.environment import LocalEnvironment
from tiny_swe_agent.model import OpenAIChatModel
from tiny_swe_agent.run import init_git_baseline

FIX = "sed -i 's|return s\\[n // 2\\]   # BUG.*|return (s[n // 2 - 1] + s[n // 2]) / 2|' calc.py"
SCRIPT = [
    "<think>先别急</think>I will say something without a code block.",          # 触发 FormatError
    "THOUGHT: look around.\n\n```bash\nls\n```",
    f"THOUGHT: fix the bug.\n\n```bash\n{FIX}\n```",
    "THOUGHT: verify.\n\n```bash\npython -m pytest -q 2>&1 | tail -3\n```",
    "THOUGHT: done.\n\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached\n```",
]
received = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        received.append(body)
        text = SCRIPT[len(received) - 1]
        resp = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        data = json.dumps(resp).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()

work = Path(tempfile.mkdtemp()) / "work"
shutil.copytree(Path(__file__).resolve().parents[1] / "demo", work)
init_git_baseline(str(work))

model = OpenAIChatModel("fake", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="x")
traj = work.parent / "t.traj.json"
agent = Agent(model, LocalEnvironment(cwd=str(work), timeout=30), AgentConfig(step_limit=10, verbose=False), str(traj))
status, sub = agent.run("fix calc.py")

assert status == "Submitted", status
assert "(s[n // 2 - 1] + s[n // 2]) / 2" in sub, sub
assert agent.n_steps == 5 and model.stats["n_calls"] == 5
# <think> 应被剔除，且 FormatError 的反馈应出现在第二次请求里
assert "<think>" not in json.dumps(received[1]["messages"])
assert "Format error" in received[1]["messages"][-1]["content"]
info = json.loads(traj.read_text())["info"]
assert info["exit_status"] == "Submitted"
print("OK  status=%s steps=%d stats=%s" % (status, agent.n_steps, model.stats))

# 额外：步数上限
received.clear(); SCRIPT[:] = ["THOUGHT: x\n\n```bash\ntrue\n```"] * 3
m2 = OpenAIChatModel("fake", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="x")
a2 = Agent(m2, LocalEnvironment(cwd=str(work), timeout=30), AgentConfig(step_limit=3, verbose=False))
assert a2.run("loop")[0] == "LimitsExceeded"
# 额外：命令超时会被杀掉并反馈
env = LocalEnvironment(cwd=str(work), timeout=1)
r = env.execute("sleep 10"); assert r["timed_out"], r
print("OK  limits + timeout")
