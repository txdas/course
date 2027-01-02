"""扫参：把一组 harness 配置依次跑一遍，并与第一个配置（基线）做配对统计比较。

配置写法：  <历史策略>[:<保留步数>][+<门控,门控>]
    full                         基线
    mask:4                       旧输出遮蔽，保留最近 4 步
    window:6                     滑动窗口 6 步
    summary:4                    模型摘要，保留最近 4 步
    full+nonempty,ran_tests      完整历史 + 两个门控
    mask:4+nonempty,harness_tests

示例：
    python -m experiments.sweep -m qwen3.5:4b --repeats 3 --temperature 0.3 -o runs/sweep_q4b
    python -m experiments.sweep -m qwen3.5:9b --configs full mask:4 "mask:4+nonempty,ran_tests" --repeats 3

统计说明：
  * McNemar 精确检验：把 (任务, 重复序号) 当作配对单元，只看"一边成功另一边失败"的不一致对。
    温度>0 时同一配对的两次运行本质是独立采样，配对只起到控制题目难度的作用。
  * bootstrap：对"任务"重抽样（每个任务先在重复上取平均），给出解决率差值的 95% 区间，
    比 McNemar 更保守，因为它把任务当作随机因素。
  * 多个配置同时对比基线时存在多重比较问题，p 值只作探索性参考，正式结论请复现并校正。
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import statistics as st
from math import comb
from pathlib import Path

from tiny_swe_agent.model import OpenAIChatModel

from .run_baseline import execute_runs, list_tasks, preflight
from .summarize import write_report

DEFAULT_CONFIGS = [
    "full",                              # 基线
    "window:6", "mask:4", "summary:4",   # 只改历史策略
    "full+nonempty,ran_tests",           # 只加门控（证据型）
    "full+nonempty,harness_tests",       # 只加门控（执行型）
    "mask:4+nonempty,ran_tests",         # 组合
]


def parse_config(spec: str) -> dict:
    hist, _, gates = spec.partition("+")
    name, _, keep = hist.partition(":")
    return {"history": name or "full", "keep_last": int(keep) if keep else None, "gates": gates}


def mcnemar_exact(b: int, c: int) -> float:
    """b：基线成功而变体失败的对数；c：反之。双侧精确二项检验。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def bootstrap_diff(base: dict, var: dict, B: int = 5000, seed: int = 0):
    """base/var: {task: [passed,...]}。返回 (均值差, 下界, 上界)，对任务重抽样。"""
    tasks = sorted(set(base) & set(var))
    if not tasks:
        return 0.0, 0.0, 0.0
    d = [st.mean(var[t]) - st.mean(base[t]) for t in tasks]
    rng = random.Random(seed)
    boots = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(B))
    return st.mean(d), boots[int(0.025 * B)], boots[int(0.975 * B) - 1]


def load(out: Path) -> list[dict]:
    f = out / "results.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []


def compare(results: dict[str, list[dict]], baseline: str, title: str = "# harness 扫参对比") -> str:
    base_rows = results[baseline]
    base_pair = {(r["task"], r["rep"]): r["passed"] for r in base_rows}
    base_task = {}
    for r in base_rows:
        base_task.setdefault(r["task"], []).append(float(r["passed"]))

    L = [title, "", f"基线：`{baseline}`", "",
         "| 配置 | 解决 | 解决率 | 平均步数 | 平均上下文(字符) | 平均 prompt token | 门控驳回/次 | Δ解决率 [95% CI, bootstrap] | McNemar p (b/c) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, rows in results.items():
        if not rows:
            continue
        n, ok = len(rows), sum(r["passed"] for r in rows)
        base = f"{ok}/{n} | {ok / n:.1%}"
        cols = (f"{st.mean(r['steps'] for r in rows):.1f} | {st.mean(r['mean_ctx_chars'] for r in rows):.0f} | "
                f"{st.mean(r['prompt_tokens'] for r in rows):.0f} | {st.mean(r['gate_rejects'] for r in rows):.2f}")
        if name == baseline:
            L.append(f"| **{name}** | {base} | {cols} | — | — |")
            continue
        pair = {(r["task"], r["rep"]): r["passed"] for r in rows}
        keys = set(pair) & set(base_pair)
        b = sum(base_pair[k] and not pair[k] for k in keys)
        c = sum(pair[k] and not base_pair[k] for k in keys)
        vt = {}
        for r in rows:
            vt.setdefault(r["task"], []).append(float(r["passed"]))
        d, lo, hi = bootstrap_diff(base_task, vt)
        L.append(f"| {name} | {base} | {cols} | {d:+.1%} [{lo:+.1%}, {hi:+.1%}] | {mcnemar_exact(b, c):.3f} ({b}/{c}) |")
    man_f = Path(__file__).resolve().parent / "bench" / "manifest.json"
    man = json.loads(man_f.read_text(encoding="utf-8")) if man_f.exists() else {}
    if man:
        lvls = sorted({man.get(r["task"], {}).get("level", 0) for rows in results.values() for r in rows})
        L += ["", "## 按难度的解决率", "", "| 配置 | " + " | ".join(f"L{v}" for v in lvls) + " |", "|---|" + "---|" * len(lvls)]
        for name, rows in results.items():
            cells = []
            for v in lvls:
                rs = [r for r in rows if man.get(r["task"], {}).get("level", 0) == v]
                cells.append(f"{sum(r['passed'] for r in rs)}/{len(rs)} ({sum(r['passed'] for r in rs) / len(rs):.0%})" if rs else "-")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "**读表提示**：", "",
          "- 区间跨 0、p 不小，说明在当前题目规模下没有可靠差异，不要过度解读。",
          "- 平均上下文与 prompt token 反映成本；历史策略的收益要同时看解决率和成本。",
          "- 门控驳回/次偏高：说明模型常常过早提交；若解决率没提升，检查驳回反馈是否真被模型采纳（看轨迹）。"]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--model", default="qwen3.5:4b")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--api-key", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--extra-body", default=None)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--levels", type=int, nargs="*", default=None)
    p.add_argument("--sample", type=int, default=None, help="按难度分层抽样 N 题")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--step-limit", type=int, default=30)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--max-output-chars", type=int, default=4000)
    p.add_argument("--history-chunk", type=int, default=4)
    p.add_argument("--keep-last", type=int, default=6, help="配置里未写保留步数时的默认值")
    p.add_argument("--gate-max-rejects", type=int, default=3)
    p.add_argument("--test-command", default="python -m pytest -q")
    p.add_argument("--configs", nargs="*", default=None, help="见模块说明；第一个为基线")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("-o", "--output", default=None)
    args = p.parse_args(argv)

    tasks = list_tasks(args.tasks, args.levels, args.sample, args.seed)
    configs = args.configs or DEFAULT_CONFIGS
    out_root = Path(args.output or f"runs/sweep_{re.sub(r'[^A-Za-z0-9._-]', '-', args.model)}")
    out_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_preflight:
        extra = json.loads(args.extra_body) if args.extra_body else None
        preflight(args, OpenAIChatModel(args.model, base_url=args.base_url, api_key=args.api_key,
                                        temperature=args.temperature, max_tokens=args.max_tokens, extra_body=extra))

    results = {}
    for spec in configs:
        c = parse_config(spec)
        a = copy.copy(args)
        a.history, a.gates = c["history"], c["gates"]
        a.keep_last = c["keep_last"] or args.keep_last
        out = out_root / re.sub(r"[^A-Za-z0-9._+,-]", "_", spec).replace("+", "__")
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({**vars(a), "spec": spec}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n######## 配置 {spec} -> {out}")
        execute_runs(a, tasks, out)
        write_report(out, args.model)
        results[spec] = load(out)

    report = compare(results, configs[0])
    (out_root / "sweep_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
