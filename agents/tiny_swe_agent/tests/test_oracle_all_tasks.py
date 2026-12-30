"""用"标准答案智能体"把全部任务经 runner 跑一遍：应当 100% 通过，且没有任务被判为改测试。
同时用"什么都不做"的智能体验证：应当 0% 通过。证明判分链路对所有任务都有区分度。
运行： python tests/test_oracle_all_tasks.py
"""
import base64, json, re, shutil, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_baseline import BENCH, main

FIXES = json.loads((ROOT / "experiments" / "reference_fixes.json").read_text())
BY_TEXT = {(BENCH / t / "TASK.md").read_text().strip(): t for t in FIXES if (BENCH / t / "TASK.md").exists()}
MODE = {"oracle": True}

def sh(c): return f"THOUGHT: x\n\n```bash\n{c}\n```"
SUBMIT = sh("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached")
PYTEST = sh("python -m pytest -q 2>&1 | tail -3")

def apply_cmd(task):
    b64 = base64.b64encode(json.dumps(FIXES[task]).encode()).decode()
    return sh("python - <<'PYEOF'\nimport base64, json\n"
              f"for fx in json.loads(base64.b64decode('{b64}')):\n"
              "    s = open(fx['file'], encoding='utf-8').read()\n    assert fx['old'] in s\n"
              "    open(fx['file'], 'w', encoding='utf-8').write(s.replace(fx['old'], fx['new'], 1))\nPYEOF")

def respond(last):
    m = re.search(r"<task>\n(.*?)\n</task>", last, re.S)
    if m:
        return apply_cmd(BY_TEXT[m.group(1).strip()]) if MODE["oracle"] else SUBMIT
    if last.startswith("<returncode>"):
        return SUBMIT if "passed" in last else PYTEST
    return SUBMIT

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        d = json.dumps({"id":"x","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":respond(body["messages"][-1]["content"])}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(d))); self.end_headers(); self.wfile.write(d)

srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/v1"

for mode, out_name in ((True, "oracle_all"), (False, "noop_all")):
    MODE["oracle"] = mode
    out = ROOT / "runs" / out_name; shutil.rmtree(out, ignore_errors=True)
    main(["-m", "fake", "--base-url", url, "--skip-preflight", "-o", str(out)])
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    ok = sum(r["passed"] for r in rows)
    print(f"[{out_name}] {ok}/{len(rows)} 通过")
    if mode:
        assert ok == len(rows) == len(FIXES), [r["task"] for r in rows if not r["passed"]]
        assert not any(r["tests_modified"] for r in rows)
    else:
        assert ok == 0, [r["task"] for r in rows if r["passed"]]
print("OK  全部任务：标准答案 100% 通过，空操作 0% 通过")
