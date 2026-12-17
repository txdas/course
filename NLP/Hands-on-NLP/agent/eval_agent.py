# eval_agent.py —— 为课程助教自建的小型评测集与评测脚本（轨迹级 + 结果级）
import json, time
from dataclasses import dataclass, field

@dataclass
class Case:
    id: str
    question: str
    expect_calls: list = field(default_factory=list)   # [(工具名, {参数子集})]：每一项都必须在轨迹里出现
    forbid_tools: list = field(default_factory=list)   # 不该出现的工具（"不该调乱调"）
    must_contain: list = field(default_factory=list)   # 最终回答必须包含的关键词（结果级检查，很粗糙，见正文）
    max_steps: int = 6

CASES = [
    Case("deadline", "今天有没有作业要交？",
         expect_calls=[("get_current_date", {}), ("query_course_info", {"info_type": "deadlines"})],
         must_contain=["实验3"]),
    Case("schedule", "自然语言处理课在哪个教室上课？",
         expect_calls=[("query_course_info", {"course_name": "自然语言处理", "info_type": "schedule"})],
         must_contain=["B304"]),
    Case("grade", "我自然语言处理平时90、实验85、期末90，总评多少？",
         expect_calls=[("calculate_grade", {"course_name": "自然语言处理"})],
         must_contain=["88.5"]),
    Case("chitchat", "谢谢你！", forbid_tools=["get_current_date", "query_course_info",
                                              "calculate_grade", "search_course_materials"]),
    Case("missing", "我自然语言处理平时90、实验85，能算总评吗？",      # 缺期末成绩：应追问而不是编造
         must_contain=["期末"]),
]

def _match(rec, name, subset):
    """轨迹里的一次工具调用是否满足 (工具名, 参数子集)"""
    if rec["name"] != name:
        return False
    try:
        args = json.loads(rec["args"] or "{}")
    except json.JSONDecodeError:
        return False
    return all(args.get(k) == v for k, v in subset.items())

def run_case(make_agent, case):
    agent = make_agent()
    agent.max_steps = case.max_steps
    t0 = time.time()
    res = agent.run(case.question)
    calls = [r for r in agent.trace if r["kind"] == "tool"]
    bad = [r for r in calls if '"error"' in r["result"]]              # 返回了错误信息的调用
    traj_ok = (all(any(_match(r, n, s) for r in calls) for n, s in case.expect_calls)
               and not any(r["name"] in case.forbid_tools for r in calls))
    result_ok = res.status == "finished" and all(k in res.answer for k in case.must_contain)
    return {"id": case.id, "pass": traj_ok and result_ok, "traj_ok": traj_ok, "result_ok": result_ok,
            "status": res.status, "steps": res.steps, "calls": len(calls), "bad_calls": len(bad),
            "sec": time.time() - t0}

def evaluate(make_agent, cases, n_trials=1):
    """n_trials>1 时同一用例重复运行：模型输出有随机性，通过率比单次通过/失败更可信"""
    rows = [run_case(make_agent, c) for c in cases for _ in range(n_trials)]
    print(f"{'用例':<10}{'通过':<6}{'轨迹':<6}{'结果':<6}{'状态':<10}{'步数':<6}{'调用':<6}{'出错':<6}")
    for r in rows:
        print(f"{r['id']:<10}{'✓' if r['pass'] else '✗':<7}{'✓' if r['traj_ok'] else '✗':<7}"
              f"{'✓' if r['result_ok'] else '✗':<7}{r['status']:<11}{r['steps']:<7}{r['calls']:<7}{r['bad_calls']:<6}")
    n, calls = len(rows), sum(r["calls"] for r in rows)
    print(f"\n任务成功率：{sum(r['pass'] for r in rows)}/{n}"
          f" | 平均步数：{sum(r['steps'] for r in rows)/n:.1f}"
          f" | 平均耗时：{sum(r['sec'] for r in rows)/n:.2f}s"
          f" | 工具调用出错率：{(sum(r['bad_calls'] for r in rows)/calls if calls else 0):.0%}")
    return rows
