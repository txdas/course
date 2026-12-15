# demo_plan.py
from backends import make_backend
from agent import Agent
from tools import TOOL_FUNCS, TOOLS_SCHEMA, SYSTEM_PROMPT
from plan_execute import plan_and_execute

backend = make_backend()
def make_agent():
    ag = Agent(backend, SYSTEM_PROMPT, max_steps=4, verbose=False)
    ag.register_all(TOOL_FUNCS, TOOLS_SCHEMA)
    return ag

answer, done = plan_and_execute("帮我安排这周的学习：先看有哪些作业要交，再结合实验4的要求，给出每天做什么的建议。",
                                backend, make_agent, list(TOOL_FUNCS))
print(answer)
