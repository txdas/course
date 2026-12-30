"""汇总 results.jsonl，生成 report.md。可单独运行：
    python -m experiments.summarize runs/baseline_gemma4-e2b
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path


def classify(r: dict) -> str:
    """把每次运行归入一个结果类别，用于失败归因。"""
    if r["passed"]:
        return "解决" + ("（但改过测试）" if r["tests_modified"] else "")
    s = r["exit_status"]
    if s.startswith("Error"):
        return "运行出错"
    if s == "LimitsExceeded":
        return "未收敛（步数耗尽）"
    if s == "Submitted":
        return "已提交但未修好"
    return s or "未结束"


def write_report(out: Path, model: str):
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return
    n = len(rows)
    solved = sum(r["passed"] for r in rows)
    reps = sorted({r["rep"] for r in rows})

    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    L = [f"# 基线实验报告：mini-SWE-agent 简化版 × {model}", ""]
    L += [f"- 总运行次数：{n}（任务 {len(by_task)} 个 × 重复 {len(reps)} 次）",
          f"- **解决率：{solved}/{n} = {solved / n:.1%}**"]
    if len(reps) > 1:
        per_rep = [sum(r["passed"] for r in rows if r["rep"] == k) / max(1, sum(r["rep"] == k for r in rows)) for k in reps]
        L.append(f"- 各轮解决率：{', '.join(f'{x:.0%}' for x in per_rep)}（标准差 {st.pstdev(per_rep):.1%}）")
    L += [f"- 平均步数：{st.mean(r['steps'] for r in rows):.1f}；平均耗时：{st.mean(r['seconds'] for r in rows):.0f}s",
          f"- 平均 token（累计 prompt / completion）：{st.mean(r['prompt_tokens'] for r in rows):.0f} / "
          f"{st.mean(r['completion_tokens'] for r in rows):.0f}",
          f"- 平均每次运行的格式错误数：{st.mean(r['format_errors'] for r in rows):.2f}；命令超时：{sum(r['timeouts'] for r in rows)} 次",
          f"- 改动测试文件的运行：{sum(r['tests_modified'] for r in rows)} 次（判分时已用原始测试覆盖）"]
    if "mean_ctx_chars" in rows[0]:
        L += [f"- 平均每步上下文长度：{st.mean(r['mean_ctx_chars'] for r in rows):.0f} 字符（峰值均值 {st.mean(r['max_ctx_chars'] for r in rows):.0f}）",
              f"- 提交门控驳回：平均每次运行 {st.mean(r['gate_rejects'] for r in rows):.2f} 次；摘要调用：平均 {st.mean(r.get('summary_calls', 0) for r in rows):.2f} 次"]
    cfg_file = out / "config.json"
    if cfg_file.exists():
        c = json.loads(cfg_file.read_text(encoding="utf-8"))
        L.insert(2, f"- 配置：history={c.get('history', 'full')}（keep_last={c.get('keep_last')}），gates={c.get('gates') or '无'}，"
                    f"temperature={c.get('temperature')}，step_limit={c.get('step_limit')}")
    L.append("")

    man_f = Path(__file__).resolve().parent / "bench" / "manifest.json"
    man = json.loads(man_f.read_text(encoding="utf-8")) if man_f.exists() else {}
    if man:
        by_lv = defaultdict(list)
        for r in rows:
            by_lv[man.get(r["task"], {}).get("level", 0)].append(r)
        L += ["## 按难度", "", "| 难度 | 解决 | 解决率 | 平均步数 | 平均上下文(字符) |", "|---|---|---|---|---|"]
        for lv in sorted(by_lv):
            rs = by_lv[lv]
            ctx = f"{st.mean(r['mean_ctx_chars'] for r in rs):.0f}" if "mean_ctx_chars" in rs[0] else "-"
            L.append(f"| L{lv} | {sum(r['passed'] for r in rs)}/{len(rs)} | {sum(r['passed'] for r in rs) / len(rs):.0%} | "
                     f"{st.mean(r['steps'] for r in rs):.1f} | {ctx} |")
        L.append("")
    L += ["## 按任务", "", "| 任务 | 解决 | 平均步数 | 平均格式错误 | 主要结局 |", "|---|---|---|---|---|"]
    for t, rs in sorted(by_task.items()):
        top = Counter(classify(r) for r in rs).most_common(1)[0][0]
        L.append(f"| {t} | {sum(r['passed'] for r in rs)}/{len(rs)} | {st.mean(r['steps'] for r in rs):.1f} | "
                 f"{st.mean(r['format_errors'] for r in rs):.2f} | {top} |")

    L += ["", "## 结局分布", "", "| 结局 | 次数 |", "|---|---|"]
    for k, v in Counter(classify(r) for r in rows).most_common():
        L.append(f"| {k} | {v} |")

    L += ["", "## 复盘建议", "",
          "- 轨迹在 `<任务>/rep<k>.traj.json`，对应 patch 在 `rep<k>.patch`。先看“未收敛”和“已提交但未修好”的几条。",
          "- 格式错误占比高：先改提示词或降低温度，再考虑换更大的模型。",
          "- 步数耗尽：检查是否反复执行同一命令、是否被超长输出占满上下文。"]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    d = Path(sys.argv[1])
    write_report(d, d.name)
    print((d / "report.md").read_text(encoding="utf-8"))
