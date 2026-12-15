# demo_memory.py —— 装配：向量版课程资料检索 + 长期记忆 + 摘要记忆
from backends import make_backend
from memory import *
from tools import TOOL_FUNCS, TOOLS_SCHEMA, SYSTEM_PROMPT, MATERIALS

embedder = load_embedder()
store = build_course_store(embedder, MATERIALS)
ltm = LongTermMemory(embedder, "memory.json")

agent = SummaryMemoryAgent(make_backend(), SYSTEM_PROMPT, max_steps=6, max_chars=6000)
agent.register_all(TOOL_FUNCS, TOOLS_SCHEMA)
agent.register(make_search_tool(store), next(s for s in TOOLS_SCHEMA if s["function"]["name"] == "search_course_materials"))  # 同名覆盖：换成向量版
agent.register(ltm.save, MEMORY_SCHEMAS[0])
agent.register(ltm.recall, MEMORY_SCHEMAS[1])

agent.run("记一下：我的期末考试在1月8日，以后回答请先给结论再解释。")
# 重启程序后（memory.json 还在），新开一个 agent，再问：
#   agent.run("我的考试是哪天？")  → 模型应调用 recall_memory 取回
