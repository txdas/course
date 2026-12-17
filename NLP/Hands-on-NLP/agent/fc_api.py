# fc_api.py —— 兼容 OpenAI 接口的完整 function calling 循环
import os
from openai import OpenAI              # pip install "openai>=1.40"；接口随版本可能调整，请核实
from tools import TOOLS_SCHEMA, SYSTEM_PROMPT, run_tool

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),    # 为空则使用 SDK 默认地址
    api_key=os.environ["LLM_API_KEY"],     # 缺失会直接报 KeyError，提醒你先配置环境变量
)
MODEL = os.environ["LLM_MODEL"]            # 模型名因服务商而异，故不设默认值


def chat_with_tools(user_input, messages=None, max_rounds=5, verbose=True):
    """一次用户提问 → 若干轮"模型调用 + 工具执行" → 最终回答。返回 (回答, 更新后的消息历史)"""
    if messages is None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": user_input})

    for round_id in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS_SCHEMA,
            tool_choice="auto",          # 由模型决定是否调用；"none"/"required" 见 9.2.2
            temperature=0,               # 工具调用场景追求稳定，不要随机
            # parallel_tool_calls=True,  # OpenAI 支持；其他兼容服务是否支持请核实
        )
        msg = resp.choices[0].message

        # 终止条件：本轮没有调用意图 → 模型认为信息足够，这就是最终回答
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content})
            return msg.content, messages

        # 先把"带调用意图的 assistant 消息"原样放进历史，后面的 tool 消息才有对应关系
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })
        # 同一轮可能有多个调用（并行调用）：逐个执行，每个结果用 tool_call_id 对应回去
        for tc in msg.tool_calls:
            result = run_tool(tc.function.name, tc.function.arguments)
            if verbose:
                print(f"[第{round_id}轮] {tc.function.name}({tc.function.arguments}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    # 轮数用尽仍未得到最终回答：明确告知，而不是无限循环或静默失败
    return "（已达到最大轮数，任务未完成，请换一种问法或缩小问题范围。）", messages


if __name__ == "__main__":
    for q in [
        "今天有没有作业要交？",                                   # 串行：先查日期，再查作业
        "自然语言处理和机器学习这两门课最近的作业分别什么时候截止？",   # 并行：两次独立查询
        "我自然语言处理平时90分、实验85分，期末还没考，能算总评吗？",    # 缺参：应追问而非瞎填
    ]:
        print(f"\n用户：{q}")
        answer, _ = chat_with_tools(q)
        print(f"助教：{answer}")
