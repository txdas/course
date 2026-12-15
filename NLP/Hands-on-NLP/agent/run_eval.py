# run_eval.py
from backends import make_backend
from agent import Agent
from tools import TOOL_FUNCS, TOOLS_SCHEMA, SYSTEM_PROMPT
from eval_agent import CASES, evaluate

backend = make_backend()
def make_agent():                       # 每个用例用全新的 Agent，避免上一题的历史污染下一题
    ag = Agent(backend, SYSTEM_PROMPT, verbose=False)
    ag.register_all(TOOL_FUNCS, TOOLS_SCHEMA)
    return ag

evaluate(make_agent, CASES, n_trials=3)     # 真实模型建议 n_trials>=3
