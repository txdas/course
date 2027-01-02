"""复现 SWE-agent 论文（Yang et al., 2024）的核心方法论：Agent-Computer Interface (ACI) 及其消融实验。

论文的主张：给语言模型智能体设计"专为它用的"交互界面，比让它直接用通用 shell 效果好得多。ACI 的要点：
    * 文件查看器：带行号、一次只显示有限行（论文默认 100），用 goto/scroll 翻动
    * 编辑命令：按行范围替换，并回显更新后的窗口；Python 文件做语法检查，出错就拒绝并给出前后对照
    * 搜索命令：摘要式（只告诉"哪些文件有几处匹配"，超过 50 个文件就要求缩小范围）
    * 信息丰富的反馈：命令无输出时明确告知
    * 上下文管理：只保留最近 5 条观察，更早的折叠
本脚本在 bench 任务集上跑论文风格的对比：

    臂                 含义
    shell              shell-only 基线（bash + submit）                     ← 论文的 shell-only
    aci                默认 ACI（搜索+100 行查看器+带 lint 的 edit）          ← 论文的默认 SWE-agent
    aci-nolint         edit 不做语法检查                                     ← 论文的"无 linting"消融
    aci-noedit         去掉 edit，改回 sed/脚本编辑                          ← 论文的"无 edit"消融
    aci-nosearch       去掉 find_file/search_dir/search_file                 ← 论文的"无搜索"消融
    aci-win30          查看器窗口 30 行                                      ← 论文的窗口消融
    aci-winfull        查看器显示整个文件                                    ← 论文的窗口消融
    aci-fullhist       不折叠旧观察（完整历史）                              ← 论文的上下文消融

所有臂统一：历史折叠 = 最近 5 条观察（mask:5），无提交门控，同一批题、同一模型、同一采样参数。
未复现的部分见 README_aci.md（迭代式搜索、示范轨迹、flake8 的未定义名检查）。

示例：
    python -m experiments.aci_bench -m qwen3.5:4b --sample 30 --repeats 3 --temperature 0.3
    python -m experiments.aci_bench -m qwen3.5:9b --arms shell aci aci-nolint --levels 2 3
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import statistics as st
from pathlib import Path

from tiny_swe_agent.model import OpenAIChatModel

from .run_baseline import execute_runs, list_tasks, preflight
from .summarize import write_report
from .sweep import compare, load

ARMS = {
    "shell": dict(interface="shell"),
    "aci": dict(interface="aci"),
    "aci-nolint": dict(interface="aci", aci_no_lint=True),
    "aci-noedit": dict(interface="aci", aci_no_edit=True),
    "aci-nosearch": dict(interface="aci", aci_no_search=True),
    "aci-win30": dict(interface="aci", aci_window=30),
    "aci-winfull": dict(interface="aci", aci_window=0),
    "aci-fullhist": dict(interface="aci", history="full"),
}
COMMON = dict(history="mask", keep_last=5, gates="", aci_window=100,
              aci_no_search=False, aci_no_edit=False, aci_no_lint=False)

GROUPS = [  # 工具使用表的列：(列名, 命令集合)
    ("open", {"open"}), ("goto/scroll", {"goto", "scroll_down", "scroll_up"}), ("edit/create", {"edit", "create"}),
    ("搜索", {"find_file", "search_dir", "search_file"}), ("其他 bash", {"bash"}), ("submit", {"submit"}),
]


def usage_table(results: dict[str, list[dict]]) -> str:
    """论文风格的行为分析：各臂平均每次运行用了多少次各类命令、lint 驳回多少次。"""
    L = ["## 工具使用（平均每次运行的命令数）", "",
         "| 臂 | 步数 | " + " | ".join(g for g, _ in GROUPS) + " | lint 驳回 | 残留语法错误 | 格式错误 |",
         "|---|---|" + "---|" * len(GROUPS) + "---|---|---|"]
    for name, rows in results.items():
        if not rows:
            continue
        cells = [f"{st.mean(sum(r.get('cmd_counts', {}).get(c, 0) for c in cmds) for r in rows):.2f}" for _, cmds in GROUPS]
        L.append(f"| {name} | {st.mean(r['steps'] for r in rows):.1f} | " + " | ".join(cells) +
                 f" | {st.mean(r.get('lint_rejects', 0) for r in rows):.2f} | {st.mean(r.get('syntax_errors_left', 0) for r in rows):.2f}"
                 f" | {st.mean(r['format_errors'] for r in rows):.2f} |")
    L += ["", "读法：`aci` 行的 `edit/create` 远多于 `其他 bash`，说明模型确实在用专用命令；",
          "`lint 驳回` 大于 0 说明护栏拦下过会引入语法错误的编辑；`残留语法错误` 是运行结束时仍无法解析的 .py 文件数，",
          "关闭 lint 的臂若该列明显更高，说明语法护栏确实在起作用。", ""]
    return "\n".join(L)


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
    p.add_argument("--sample", type=int, default=None, help="按难度分层抽样 N 题（各臂共用同一批）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--step-limit", type=int, default=30)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--max-output-chars", type=int, default=4000)
    p.add_argument("--history-chunk", type=int, default=4)
    p.add_argument("--gate-max-rejects", type=int, default=3)
    p.add_argument("--test-command", default="python -m pytest -q")
    p.add_argument("--arms", nargs="*", default=None, choices=list(ARMS), help="默认跑全部 8 个臂；第一个臂为对照")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("-o", "--output", default=None)
    args = p.parse_args(argv)

    arms = args.arms or list(ARMS)
    tasks = list_tasks(args.tasks, args.levels, args.sample, args.seed)
    out_root = Path(args.output or f"runs/aci_{re.sub(r'[^A-Za-z0-9._-]', '-', args.model)}")
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"题数 {len(tasks)} × 重复 {args.repeats} × 臂 {len(arms)} = {len(tasks) * args.repeats * len(arms)} 次运行")

    if not args.skip_preflight:
        extra = json.loads(args.extra_body) if args.extra_body else None
        preflight(args, OpenAIChatModel(args.model, base_url=args.base_url, api_key=args.api_key,
                                        temperature=args.temperature, max_tokens=args.max_tokens, extra_body=extra))

    results = {}
    for arm in arms:
        a = copy.copy(args)
        for k, v in {**COMMON, **ARMS[arm]}.items():
            setattr(a, k, v)
        out = out_root / arm
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({**vars(a), "arm": arm}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n######## 臂 {arm} -> {out}")
        execute_runs(a, tasks, out)
        write_report(out, args.model)
        results[arm] = load(out)

    parts = []
    if "shell" in results and len(results) > 1:
        parts.append(compare(results, "shell", title="# ACI 基准：各臂相对 shell-only"))
    abl = {k: v for k, v in results.items() if k == "aci" or k.startswith("aci-")}
    if "aci" in abl and len(abl) > 1:
        parts.append(compare(abl, "aci", title="# 消融：各变体相对默认 ACI"))
    if not parts:
        parts.append(compare(results, arms[0], title="# ACI 基准"))
    parts.append(usage_table(results))
    report = "\n\n".join(parts)
    (out_root / "aci_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
