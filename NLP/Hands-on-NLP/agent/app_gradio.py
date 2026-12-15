# app_gradio.py（1/3）—— 案例一：会用工具的课程助教（Gradio 聊天界面，展示每一步工具调用）
# 在 Gradio 6.33 上实测；Gradio 4/5 的 Chatbot 需要额外写 type="messages"，请核实你的版本
import queue, threading, functools
import gradio as gr
from backends import make_backend                       # BACKEND=api | local 切换，见 9.3
from memory import load_embedder, build_course_store, make_search_tool
from agent import Agent, AgentResult
from tools import TOOL_FUNCS, TOOLS_SCHEMA, SYSTEM_PROMPT, MATERIALS


@functools.lru_cache(maxsize=1)
def shared_resources():
    """模型与向量库只加载一次，所有会话共享（本地大模型绝不能每个会话各加载一份）"""
    return make_backend(), build_course_store(load_embedder(), MATERIALS)


def build_agent():
    """每个浏览器会话一个独立的 Agent：对话历史互不串台"""
    backend, store = shared_resources()
    agent = Agent(backend, SYSTEM_PROMPT, max_steps=6, timeout_s=120, verbose=False)
    agent.register_all(TOOL_FUNCS, TOOLS_SCHEMA)
    search_schema = next(s for s in TOOLS_SCHEMA if s["function"]["name"] == "search_course_materials")
    agent.register(make_search_tool(store), search_schema)         # 换成 9.4 的向量检索版
    return agent

# app_gradio.py（2/3）
def tool_bubble(rec):
    """把一条工具调用轨迹渲染成聊天里的一个可折叠气泡"""
    failed = '"error"' in rec["result"]
    return {"role": "assistant",
            "content": f"**参数**：`{rec['args']}`\n\n**结果**：`{rec['result'][:600]}`",
            "metadata": {"title": f"{'⚠️' if failed else '🔧'} 调用工具：{rec['name']}", "status": "done"}}


def respond(message, chat, agent):
    """生成器：每产生一条轨迹就 yield 一次，界面随之更新（流式展示）"""
    if not message.strip():
        yield chat, agent, ""
        return
    agent = agent or build_agent()
    chat = chat + [{"role": "user", "content": message}]
    yield chat, agent, ""

    events = queue.Queue()
    agent.listener = events.put                                     # 轨迹记录 → 队列

    def work():                                                     # 智能体在后台线程里跑，界面线程只读队列
        try:
            events.put(agent.run(message))
        except Exception as e:                                      # 任何异常都要让界面看得到，不能悄悄卡死
            events.put(e)
    threading.Thread(target=work, daemon=True).start()

    while True:
        item = events.get()
        if isinstance(item, (AgentResult, Exception)):
            break
        if item["kind"] == "tool":
            chat = chat + [tool_bubble(item)]
            yield chat, agent, ""
        elif item["kind"] == "format_error":
            chat = chat + [{"role": "assistant", "content": f"`{item['detail']}`",
                            "metadata": {"title": "⚠️ 模型输出了格式错误的工具调用，正在让它重试", "status": "done"}}]
            yield chat, agent, ""

    answer = item.answer if isinstance(item, AgentResult) else f"（出错了：{type(item).__name__}: {item}）"
    chat = chat + [{"role": "assistant", "content": answer}]
    yield chat, agent, ""


# app_gradio.py（3/3）
with gr.Blocks(title="课程助教小助手") as demo:
    gr.Markdown("# 🎓 课程助教小助手（会用工具）\n可以问：作业截止日期、课表、成绩计算、课程资料。点开灰色气泡可以看到每一步工具调用。")
    chatbot = gr.Chatbot(height=480)
    state = gr.State(None)                                          # 每个会话的 Agent
    with gr.Row():
        box = gr.Textbox(placeholder="例如：今天有没有作业要交？", show_label=False, scale=8)
        clear = gr.Button("清空对话", scale=1)
    gr.Examples(["今天有没有作业要交？", "自然语言处理课在哪个教室？",
                 "实验4要求做什么？", "我自然语言处理平时90、实验85、期末90，总评多少？"], inputs=box)
    box.submit(respond, [box, chatbot, state], [chatbot, state, box])
    clear.click(lambda: ([], None), None, [chatbot, state])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1")                    # 仅本机访问；不要随意 share=True，见常见问题
