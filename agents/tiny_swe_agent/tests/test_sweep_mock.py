"""扫参端到端测试：用"只看最后一条 user 消息"的无状态假模型，验证
历史策略 + 提交门控 + 扫参 + 统计 全流程。
假模型是个"偷懒者"：拿到任务先直接提交；被门控驳回后才会去修复、跑测试、再提交。
所以：无门控配置应全部失败，有门控配置应全部通过。
运行： python tests/test_sweep_mock.py
"""
import json, shutil, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sweep import main

FIX = "sed -i 's|return s\\[n // 2\\]   # BUG.*|return (s[n // 2 - 1] + s[n // 2]) / 2|' calc.py"
def sh(c): return f"THOUGHT: x\n\n```bash\n{c}\n```"
SUBMIT = sh("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached")
PYTEST = sh("python -m pytest -q 2>&1 | tail -3")

def respond(last: str) -> str:
    if "<task>" in last: return SUBMIT                                    # 偷懒：直接提交
    if last.startswith("Submission rejected"):
        return sh(FIX) if ("no changes" in last or "still fails" in last) else PYTEST
    if last.startswith("<returncode>"):
        return SUBMIT if "passed" in last else PYTEST                    # 修完(输出为空)→跑测试→通过→提交
    return SUBMIT

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = respond(body["messages"][-1]["content"])
        d = json.dumps({"id":"x","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":text}}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(d))); self.end_headers(); self.wfile.write(d)

srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
out = ROOT / "runs" / "sweep_mock"; shutil.rmtree(out, ignore_errors=True)
main(["-m", "fake", "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--skip-preflight",
      "--tasks", "median_even", "--repeats", "4", "-o", str(out),
      "--configs", "full", "mask:2+nonempty,ran_tests", "window:3+nonempty,harness_tests"])

rep = (out / "sweep_report.md").read_text()
rate = {}
for d in out.iterdir():
    if d.is_dir():
        rows = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines()]
        rate[d.name] = (sum(r["passed"] for r in rows), len(rows), sum(r["gate_rejects"] for r in rows))
print(rate)
assert rate["full"][:2] == (0, 4)
vals = {k: v for k, v in rate.items() if k != "full"}
assert all(v[0] == 4 and v[2] >= 4 for v in vals.values()), vals      # 门控配置全部通过，且每次至少驳回一次
assert "0.125 (0/4)" in rep, rep                                      # McNemar：b=0, c=4 → p=0.125
assert "+100.0%" in rep
print("OK  sweep 全流程：无门控 0/4，有门控 4/4，统计表生成")
