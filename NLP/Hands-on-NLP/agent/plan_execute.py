# plan_execute.py —— 先规划再执行（Plan-and-Execute）的最小示例，含一次重规划
import json
from agent import Agent
from tools import SYSTEM_PROMPT

PLANNER_PROMPT = (
    "你是任务规划器。把用户任务拆成 2~5 个按顺序执行的具体步骤，每一步应能用一两次工具调用完成。"
    "可用工具：{tools}。只输出 JSON 字符串数组，例如 [\"步骤1\", \"步骤2\"]，不要输出任何其他文字。"
)

def parse_steps(text):
    """从模型输出里抠出 JSON 数组；解析不了就退化为'不拆分'"""
    try:
        data = json.loads(text[text.index("["): text.rindex("]") + 1])
        if isinstance(data, list) and data and all(isinstance(s, str) for s in data):
            return data
    except ValueError:                                       # 含 JSONDecodeError 与 index 找不到
        pass
    return None

def make_plan(backend, task, tool_names, context=""):
    msgs = [{"role": "system", "content": PLANNER_PROMPT.format(tools="、".join(tool_names))},
            {"role": "user", "content": f"任务：{task}\n{context}"}]
    return parse_steps(backend.chat(msgs, None).content) or [task]

def plan_and_execute(task, backend, make_agent, tool_names, max_replans=1, verbose=True):
    steps, done, replans = make_plan(backend, task, tool_names), [], 0
    if verbose: print("初始计划：", steps)
    while steps:
        step = steps.pop(0)
        history = "\n".join(f"- {s} → {r}" for s, r, _ in done) or "（无）"
        agent = make_agent()                                 # 每步用全新的执行者：上下文干净，只带必要的前序结果
        res = agent.run(f"已完成的步骤及结果：\n{history}\n\n当前步骤：{step}\n请只完成当前步骤，并简要报告结果。")
        done.append((step, res.answer, res.status))
        if verbose: print(f"执行：{step} → [{res.status}] {res.answer[:60]}")
        if res.status != "finished" and replans < max_replans:   # 步骤失败 → 带着已知信息重新规划剩余部分
            replans += 1
            ctx = f"已完成：{[(s, r) for s, r, st in done if st == 'finished']}\n失败的步骤：{step}（原因：{res.status}）\n请只规划剩余还需要做的步骤。"
            steps = make_plan(backend, task, tool_names, ctx)
            if verbose: print("重新规划：", steps)
    summary = "\n".join(f"{i}. {s}：{r}" for i, (s, r, _) in enumerate(done, 1))
    final = backend.chat([{"role": "system", "content": "你是课程助教。请根据各步骤的结果，整理出给学生的最终答复。"},
                          {"role": "user", "content": f"任务：{task}\n各步骤结果：\n{summary}"}], None)
    return final.content, done
