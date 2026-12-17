# multi_agent.py —— 规划者 + 执行者 + 审核者：三个角色、同一个底层模型、不同的系统提示与工具
import json
from agent import Agent
from tools import TOOL_FUNCS, TOOLS_SCHEMA

PLANNER_SYS = ("你是规划者。把用户任务拆成 3~5 个具体步骤，说明每步要获取什么信息。"
               "只输出编号步骤列表，不要执行，也不要编造任何事实。")
EXECUTOR_SYS = ("你是执行者。严格按计划，用工具获取日期、作业、课表、课程资料等事实，再写出初稿。"
                "所有日期和要求必须来自工具结果，不要凭记忆写。")
REVIEWER_SYS = ("你是审核者。你的任务是挑错，而不是润色：用工具核对稿件中的日期、课程名、实验要求是否与事实一致。"
                "只输出一个 JSON 对象：{\"verdict\": \"pass\" 或 \"revise\", \"issues\": [\"问题1\", ...]}。")
REVIEW_TOOLS = {"get_current_date", "query_course_info", "search_course_materials"}   # 审核者只给只读的查询类工具


def make_role(backend, system_prompt, allowed=None):
    """一个角色 = 同一个 backend + 自己的系统提示 + 自己的工具子集 + 自己独立的消息历史"""
    ag = Agent(backend, system_prompt, max_steps=5, verbose=False)
    for s in TOOLS_SCHEMA:
        name = s["function"]["name"]
        if allowed is None or name in allowed:
            ag.register(TOOL_FUNCS[name], s)
    return ag


class Bus:
    """极简消息总线：只负责记录'谁对谁说了什么'，形成完整的交互轨迹"""
    def __init__(self):
        self.log = []
    def send(self, sender, receiver, content, show=300):
        self.log.append({"from": sender, "to": receiver, "content": content})
        print(f"{sender} → {receiver}：{content[:show]}{'…' if len(content) > show else ''}")

def parse_verdict(text):
    try:
        v = json.loads(text[text.index("{"): text.rindex("}") + 1])
        return v["verdict"], v.get("issues", [])
    except (ValueError, KeyError, TypeError):
        return "unknown", []


def ask(bus, name, agent, prompt):
    """让某个角色干活，并把它调用过的工具也记进轨迹"""
    n0 = len(agent.trace)
    res = agent.run(prompt)
    for rec in agent.trace[n0:]:
        if rec["kind"] == "tool":
            bus.send(name, "工具", f"{rec['name']}({rec['args']}) → {rec['result']}", show=120)
    return res.answer


def run_team(task, backend, max_rounds=2):
    bus = Bus()
    planner = make_role(backend, PLANNER_SYS, allowed=set())                 # 规划者不配工具
    executor = make_role(backend, EXECUTOR_SYS)
    reviewer = make_role(backend, REVIEWER_SYS, allowed=REVIEW_TOOLS)

    bus.send("用户", "规划者", task)
    plan = ask(bus, "规划者", planner, task)
    bus.send("规划者", "执行者", plan)
    draft = ask(bus, "执行者", executor, f"任务：{task}\n计划：\n{plan}\n请按计划获取事实并写出初稿。")

    status = "max_rounds"
    for r in range(1, max_rounds + 1):
        bus.send("执行者", "审核者", draft)
        verdict_text = ask(bus, "审核者", reviewer, f"任务：{task}\n待审核稿件：\n{draft}\n请核对事实并输出 JSON。")
        verdict, issues = parse_verdict(verdict_text)
        bus.send("审核者", "协调者", f"verdict={verdict}, issues={issues}")
        if verdict == "pass":
            status = "approved"; break
        if verdict == "unknown":
            status = "review_failed"; break                                  # 审核结果解析不了：不要假装通过
        draft = ask(bus, "执行者", executor, "审核者指出以下问题，请据此修改并给出完整的新稿：\n- " + "\n- ".join(issues))
    return draft, status, bus.log
