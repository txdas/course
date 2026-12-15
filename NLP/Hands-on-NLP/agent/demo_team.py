# demo_team.py
from backends import make_backend
from multi_agent import run_team

draft, status, log = run_team("帮我生成本周学习计划", make_backend())
print("\n最终状态：", status)
print("终稿：", draft)
