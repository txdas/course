# demo_agent.py —— 用法：换后端只改环境变量 BACKEND=api|local
from backends import make_backend
from agent import Agent
from tools import TOOL_FUNCS, TOOLS_SCHEMA, SYSTEM_PROMPT

agent = Agent(make_backend(), SYSTEM_PROMPT, max_steps=6, timeout_s=90)
agent.register_all(TOOL_FUNCS, TOOLS_SCHEMA)
result = agent.run("今天有没有作业要交？")
print(result)                       # AgentResult(answer=..., status='finished', steps=3, elapsed=...)
