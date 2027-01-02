"""ACI 基准端到端：假模型按参考修复推算出 open/edit 的行号范围，经真实的 ACI 工具执行。
1) `aci` 臂跑全部任务，应 100% 通过（证明每个任务都能用 ACI 的查看器+编辑完成，lint 不误拦）；
2) 全部 8 个臂在抽样任务上跑一遍，检查报告、命令统计、以及 shell/noedit 臂不出现 edit。
运行： python tests/test_aci_bench_mock.py"""
import base64, json, re, shutil, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.aci_bench import main
from experiments.run_baseline import BENCH

FIXES = json.loads((ROOT / "experiments" / "reference_fixes.json").read_text())
BY_TEXT = {(BENCH / t / "TASK.md").read_text().strip(): t for t in FIXES if (BENCH / t / "TASK.md").exists()}
PYTEST = "python -m pytest -q 2>&1 | tail -3"


def edit_steps(task):
    """把"old→new 文本替换"换算成 open + edit <起:止> 的命令序列（按运行时的行号逐步推算）。"""
    cur, steps = {}, []
    for fx in FIXES[task]:
        f = fx["file"]
        txt = cur.get(f) or (BENCH / task / f).read_text()
        pos = txt.index(fx["old"])
        start = txt[:pos].count("\n") + 1
        end = txt[:pos + len(fx["old"]) - 1].count("\n") + 1
        new_txt = txt.replace(fx["old"], fx["new"], 1)
        new_end = new_txt[:pos + len(fx["new"]) - 1].count("\n") + 1
        repl = new_txt.split("\n")[start - 1:new_end]
        steps += [f"open {f}", f"edit {start}:{end}\n" + "\n".join(repl) + "\nend_of_edit"]
        cur[f] = new_txt
    return steps


def apply_cmd(task):
    b64 = base64.b64encode(json.dumps(FIXES[task]).encode()).decode()
    return ("python - <<'PYEOF'\nimport base64, json\n"
            f"for fx in json.loads(base64.b64decode('{b64}')):\n"
            "    s = open(fx['file'], encoding='utf-8').read()\n    assert fx['old'] in s\n"
            "    open(fx['file'], 'w', encoding='utf-8').write(s.replace(fx['old'], fx['new'], 1))\nPYEOF")


def respond(messages):
    first = messages[1]["content"]
    task = BY_TEXT[re.search(r"<task>\n(.*?)\n</task>", first, re.S).group(1).strip()]
    idx = sum(m["role"] == "assistant" for m in messages)       # mask/full 视图都保留全部消息 → 可据此判断第几步
    steps = (edit_steps(task) if "end_of_edit" in first else [apply_cmd(task)]) + [PYTEST, "submit"]
    return f"THOUGHT: step {idx}\n\n```bash\n{steps[min(idx, len(steps) - 1)]}\n```"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        d = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": respond(body["messages"])}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)


srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/v1"
common = ["-m", "fake", "--base-url", url, "--skip-preflight"]

# 1) aci 臂 × 全部任务
out1 = ROOT / "runs" / "aci_all"; shutil.rmtree(out1, ignore_errors=True)
main(common + ["--arms", "aci", "-o", str(out1)])
rows = [json.loads(l) for l in (out1 / "aci" / "results.jsonl").read_text().splitlines()]
bad = [r["task"] for r in rows if not r["passed"]]
assert not bad, bad
assert all(r["lint_rejects"] == 0 and r["cmd_counts"].get("edit", 0) >= 1 and r["cmd_counts"].get("open", 0) >= 1 for r in rows)
assert not any(r["tests_modified"] for r in rows)
assert all(r["syntax_errors_left"] == 0 for r in rows)
print(f"OK  aci 臂：{len(rows)}/{len(rows)} 个任务全部能用 open+edit 完成")

# 2) 8 个臂 × 抽样
out2 = ROOT / "runs" / "aci_arms"; shutil.rmtree(out2, ignore_errors=True)
main(common + ["--sample", "6", "-o", str(out2)])
rep = (out2 / "aci_report.md").read_text()
res = {d.name: [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines()] for d in out2.iterdir() if d.is_dir()}
assert set(res) == {"shell", "aci", "aci-nolint", "aci-noedit", "aci-nosearch", "aci-win30", "aci-winfull", "aci-fullhist"}
for arm, rs in res.items():
    assert len(rs) == 6 and all(r["passed"] for r in rs), (arm, [r["task"] for r in rs if not r["passed"]])
assert all("edit" not in r["cmd_counts"] and "open" not in r["cmd_counts"] for r in res["shell"] + res["aci-noedit"])
assert all(r["cmd_counts"].get("submit") == 1 for rs in res.values() for r in rs)
assert all(r["cmd_counts"].get("edit", 0) >= 1 for arm in ("aci", "aci-nolint", "aci-nosearch", "aci-win30", "aci-winfull", "aci-fullhist") for r in res[arm])
for must in ("# ACI 基准：各臂相对 shell-only", "# 消融：各变体相对默认 ACI", "## 工具使用", "## 按难度的解决率"):
    assert must in rep, must
print("OK  8 个臂端到端：报告、命令统计、消融臂行为正确")
