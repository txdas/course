"""基线实验：在 Ollama 的 gemma4:e2b 上跑 8 个可自动验证的小型修 bug 任务。

三步走：
    1) python -m experiments.run_baseline --selfcheck              # 不连模型，先确认题目本身有效
    2) python -m experiments.run_baseline -m gemma4:e2b            # 预检 + 跑实验 + 出报告
    3) python -m experiments.run_baseline -m gemma4:e2b --repeats 3 --temperature 0.3   # 看方差

判分规则（避免模型作弊）：运行结束后，用原始测试文件覆盖工作副本里的同名测试，
再执行 `python -m pytest -q`，退出码为 0 才算解决。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from tiny_swe_agent.aci.install import install_tools
from tiny_swe_agent.aci.interface import build_instance_prompt, command_counts
from tiny_swe_agent.agent import Agent, AgentConfig
from tiny_swe_agent.environment import LocalEnvironment
from tiny_swe_agent.model import OpenAIChatModel
from tiny_swe_agent.run import init_git_baseline

from .summarize import write_report

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "bench"
IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "TASK.md")


def load_manifest() -> dict:
    f = BENCH / "manifest.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def list_tasks(selected: list[str] | None = None, levels: list[int] | None = None,
               sample: int | None = None, seed: int = 0) -> list[str]:
    """按名称/难度筛选；sample=N 时按难度分层随机抽样（固定 seed，保证不同配置用同一批题）。"""
    import random
    man = load_manifest()
    tasks = sorted(p.name for p in BENCH.iterdir() if (p / "TASK.md").exists())
    tasks = [t for t in tasks if (not selected or t in selected)
             and (not levels or man.get(t, {}).get("level") in levels)]
    if sample and sample < len(tasks):
        rng = random.Random(seed)
        by_lv: dict = {}
        for t in tasks:
            by_lv.setdefault(man.get(t, {}).get("level", 0), []).append(t)
        for v in by_lv.values():
            rng.shuffle(v)
        picked, i = [], 0
        while len(picked) < sample:  # 各难度轮流取，保持比例大致均衡
            for lv in sorted(by_lv):
                if i < len(by_lv[lv]) and len(picked) < sample:
                    picked.append(by_lv[lv][i])
            i += 1
        tasks = sorted(picked)
    return tasks


def python_env() -> dict:
    """让 agent 的 `python` 指向当前解释器（保证能 import pytest）。"""
    return {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}


def run_pytest(workdir: str) -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=workdir, capture_output=True, text=True, timeout=120,
    )
    return r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def original_tests(task_dir: Path) -> list[Path]:
    return [p for p in task_dir.rglob("test_*.py")]


def verify(workdir: str, task_dir: Path) -> dict:
    """用原始测试覆盖后再判分，并记录模型是否改过测试。"""
    tampered = False
    for src in original_tests(task_dir):
        dst = Path(workdir) / src.relative_to(task_dir)
        if not dst.exists() or dst.read_text(encoding="utf-8") != src.read_text(encoding="utf-8"):
            tampered = True
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    passed, tail = run_pytest(workdir)
    return {"passed": passed, "tests_modified": tampered, "pytest_tail": tail}


# ---------- 自检：题目本身必须"修复前失败、参考修复后通过" ----------
def selfcheck(tasks: list[str]) -> bool:
    fixes = json.loads((ROOT / "reference_fixes.json").read_text(encoding="utf-8"))
    ok_all = True
    for t in tasks:
        tmp = Path(tempfile.mkdtemp(prefix="tsa-chk-")) / "w"
        shutil.copytree(BENCH / t, tmp, ignore=IGNORE)
        before, btail = run_pytest(str(tmp))
        for fx in fixes[t]:
            f = tmp / fx["file"]
            txt = f.read_text(encoding="utf-8")
            assert txt.count(fx["old"]) == 1, f"{t}: 参考修复的 old 片段匹配 {txt.count(fx['old'])} 次（必须恰好 1 次）"
            f.write_text(txt.replace(fx["old"], fx["new"], 1), encoding="utf-8")
        after, tail = run_pytest(str(tmp))
        behavioral = "during collection" not in btail  # 修复前应是断言/运行时失败，不能是导入或语法错误
        good = (not before) and after and behavioral
        if not behavioral:
            print(f"      {t}: 修复前是收集阶段错误，不是行为性失败")
        ok_all &= good
        print(f"[{'OK' if good else 'BAD'}] {t:12s} 修复前通过={before}  修复后通过={after}")
        if not good:
            print(tail)
    return ok_all


# ---------- 预检 ----------
def _get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def preflight(args, model: OpenAIChatModel):
    root = re.sub(r"/v1/?$", "", args.base_url)
    print(f"[预检] Ollama 地址: {root}")
    try:
        ver = _get_json(f"{root}/api/version")
        print(f"[预检] Ollama 版本: {ver.get('version')}  （gemma4 需要 >= 0.20.0）")
        names = [m["name"] for m in _get_json(f"{root}/api/tags").get("models", [])]
    except Exception as e:
        raise SystemExit(f"[预检失败] 连不上 Ollama：{e}\n请确认 `ollama serve` 已启动，或用 --base-url 指定地址。")
    if args.model not in names and f"{args.model}:latest" not in names:
        raise SystemExit(f"[预检失败] 本地没有模型 {args.model}。已有: {names}\n请先执行: ollama pull {args.model}")
    print(f"[预检] 模型已就绪: {args.model}")

    t0 = time.time()
    resp = model.query([{"role": "user", "content": "Reply with exactly the single word: OK"}])
    print(f"[预检] 冒烟调用 {time.time() - t0:.1f}s，回复: {resp['content'][:60]!r}  finish={resp['finish_reason']}")
    if not resp["content"].strip():
        print("[警告] 回复内容为空：可能是思考内容耗尽了 max_tokens，可调大 --max-tokens，或关闭思考（见 README）。")

    try:  # 模型加载后，/api/ps 能看到实际生效的上下文长度
        for m in _get_json(f"{root}/api/ps").get("models", []):
            ctx = m.get("context_length")
            if ctx:
                print(f"[预检] 当前上下文长度: {ctx}")
                if ctx < 16384:
                    print("[警告] 上下文偏短，多轮轨迹会被静默截断。请用 OLLAMA_CONTEXT_LENGTH=16384 重启 ollama serve。")
            else:
                print("[预检] /api/ps 未给出 context_length，请手动执行 `ollama ps` 核对。")
    except Exception:
        pass


# ---------- 单次运行 ----------
def count_syntax_errors(workdir) -> int:
    """运行结束时工作区里无法解析的 .py 文件数：衡量"语法错误是否残留"，用于 lint 消融。"""
    import ast
    n = 0
    for f in Path(workdir).rglob("*.py"):
        if "__pycache__" in f.parts:
            continue
        try:
            ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            n += 1
    return n


def run_one(task: str, rep: int, args, out: Path) -> dict:
    task_dir = BENCH / task
    tmp = Path(tempfile.mkdtemp(prefix=f"tsa-{task}-"))
    work = tmp / "work"
    shutil.copytree(task_dir, work, ignore=IGNORE)
    init_git_baseline(str(work))

    model = OpenAIChatModel(
        args.model, base_url=args.base_url, api_key=args.api_key,
        temperature=args.temperature, max_tokens=args.max_tokens,
        extra_body=json.loads(args.extra_body) if args.extra_body else None,
    )
    env = LocalEnvironment(cwd=str(work), timeout=args.timeout, env=python_env())

    # ---- 交互界面：bash（原版）| shell（SWE-agent 论文的 shell-only 基线）| aci（论文的 ACI）----
    interface = getattr(args, "interface", "bash")
    prompt, rewrite, empty_note = "", False, False
    if interface in ("shell", "aci"):
        use_search, use_edit = not args.aci_no_search, not args.aci_no_edit
        ev = install_tools(tmp / "tools", tmp / "state", aci=(interface == "aci"), window=args.aci_window,
                           search=use_search, edit=use_edit, lint=not args.aci_no_lint)
        tools_path = ev.pop("PATH").split(os.pathsep)[0]
        ev = {k: v for k, v in ev.items() if not k.startswith("_")}
        env.env.update(ev)
        env.env["PATH"] = tools_path + os.pathsep + env.env["PATH"]  # 保留 python_env 已前置的解释器路径
        env.env["TSA_PYTHON"] = sys.executable
        prompt = build_instance_prompt(interface, window=args.aci_window, search=use_search, edit=use_edit)
        rewrite, empty_note = (interface == "aci" and use_edit), (interface == "aci")

    traj = out / task / f"rep{rep}.traj.json"
    cfg = AgentConfig(step_limit=args.step_limit, max_output_chars=args.max_output_chars, verbose=args.verbose,
                      history=args.history, history_keep_last=args.keep_last, history_chunk=args.history_chunk,
                      gates=args.gates, gate_max_rejects=args.gate_max_rejects, test_command=args.test_command,
                      instance_prompt=prompt, rewrite_edit=rewrite, empty_output_note=empty_note)
    agent = Agent(model, env, cfg, str(traj))
    rec = {"task": task, "rep": rep}
    t0 = time.time()
    try:
        status, _ = agent.run((task_dir / "TASK.md").read_text(encoding="utf-8").strip())
        patch = env.execute("git add -A && git diff --cached")["output"]
        v = verify(str(work), task_dir)
    except Exception as e:  # 连接中断等：记录后继续下一个
        status, patch, v = f"Error:{type(e).__name__}", "", {"passed": False, "tests_modified": False, "pytest_tail": str(e)}

    msgs = json.loads(traj.read_text(encoding="utf-8"))["messages"] if traj.exists() else []
    users = [m["content"] for m in msgs if m["role"] == "user"]
    rec.update(
        exit_status=status, passed=v["passed"], tests_modified=v["tests_modified"],
        steps=agent.n_steps, seconds=round(time.time() - t0, 1),
        prompt_tokens=model.stats["prompt_tokens"], completion_tokens=model.stats["completion_tokens"],
        format_errors=sum(u.startswith("Format error") for u in users),
        timeouts=sum(u.startswith("The command timed out") for u in users),
        patch_chars=len(patch),
        gate_rejects=agent.gates.rejects,
        mean_ctx_chars=round(sum(agent.ctx_chars) / max(1, len(agent.ctx_chars))),
        max_ctx_chars=max(agent.ctx_chars, default=0),
        summary_calls=getattr(agent.history, "summary_calls", 0),
        interface=interface,
        cmd_counts=command_counts(msgs),
        lint_rejects=sum("introduced new syntax error" in u for u in users),
        syntax_errors_left=count_syntax_errors(work),
    )
    (out / task).mkdir(parents=True, exist_ok=True)
    (out / task / f"rep{rep}.patch").write_text(patch, encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    return rec


def execute_runs(args, tasks: list[str], out: Path):
    """跑 tasks × repeats，结果追加到 out/results.jsonl，支持断点续跑。sweep.py 会复用它。"""
    out.mkdir(parents=True, exist_ok=True)
    results_file = out / "results.jsonl"
    done = set()
    if results_file.exists():  # 断点续跑
        done = {(r["task"], r["rep"]) for r in map(json.loads, results_file.read_text(encoding="utf-8").splitlines())}

    total = len(tasks) * args.repeats
    k = 0
    for rep in range(args.repeats):
        for t in tasks:
            k += 1
            if (t, rep) in done:
                print(f"[{k}/{total}] 跳过已完成 {t} rep{rep}")
                continue
            rec = run_one(t, rep, args, out)
            with open(results_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mark = "✔" if rec["passed"] else "✘"
            print(f"[{k}/{total}] {mark} {t:12s} rep{rep} {rec['exit_status']:<14s} "
                  f"steps={rec['steps']:<3d} fmt_err={rec['format_errors']} {rec['seconds']}s")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--model", default="gemma4:e2b")
    p.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    p.add_argument("--api-key", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096, help="含思考内容；太小会导致回复为空")
    p.add_argument("--extra-body", default=None, help='JSON，如 \'{"reasoning_effort":"none"}\' 关闭思考')
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--levels", type=int, nargs="*", default=None, help="只跑指定难度，如 --levels 2 3")
    p.add_argument("--sample", type=int, default=None, help="按难度分层抽样 N 题（固定 --seed）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--step-limit", type=int, default=30)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--max-output-chars", type=int, default=4000, help="小模型上下文有限，默认比通用值更短")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--verbose", action="store_true", help="打印每一步")
    # harness 组件
    p.add_argument("--history", choices=["full", "window", "mask", "summary"], default="full", help="历史策略")
    p.add_argument("--keep-last", type=int, default=6, help="历史策略保留的最近步数")
    p.add_argument("--history-chunk", type=int, default=4, help="summary：积累多少步旧内容压缩一次")
    p.add_argument("--gates", default="", help="提交门控，逗号分隔：nonempty,ran_tests,harness_tests")
    p.add_argument("--gate-max-rejects", type=int, default=3)
    p.add_argument("--test-command", default="python -m pytest -q", help="harness_tests 门控使用的测试命令")
    # 交互界面（SWE-agent 论文的 ACI）
    p.add_argument("--interface", choices=["bash", "shell", "aci"], default="bash",
                   help="bash=原版；shell=论文的 shell-only 基线（bash+submit）；aci=带查看器/编辑/搜索的 ACI")
    p.add_argument("--aci-window", type=int, default=100, help="查看器窗口行数；0 表示显示整个文件")
    p.add_argument("--aci-no-search", action="store_true", help="消融：去掉 find_file/search_dir/search_file")
    p.add_argument("--aci-no-edit", action="store_true", help="消融：去掉 edit 命令")
    p.add_argument("--aci-no-lint", action="store_true", help="消融：edit 不做语法检查")
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    args = p.parse_args(argv)

    tasks = list_tasks(args.tasks, args.levels, args.sample, args.seed)
    if args.selfcheck:
        raise SystemExit(0 if selfcheck(tasks) else 1)

    out = Path(args.output or f"runs/baseline_{re.sub(r'[^A-Za-z0-9._-]', '-', args.model)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.skip_preflight:
        preflight(args, OpenAIChatModel(args.model, base_url=args.base_url, api_key=args.api_key,
                                        temperature=args.temperature, max_tokens=args.max_tokens,
                                        extra_body=json.loads(args.extra_body) if args.extra_body else None))

    execute_runs(args, tasks, out)
    write_report(out, args.model)
    print(f"\n报告: {out/'report.md'}")


if __name__ == "__main__":
    main()
