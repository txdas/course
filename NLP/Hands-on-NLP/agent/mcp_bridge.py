# mcp_bridge.py —— 把 MCP 服务器上的工具接进 9.3 的 Agent（最简版：每次调用临时连接一次）
import asyncio, sys, json
from mcp import Client, StdioServerParameters      # mcp 2.x；1.x 的写法见表9-3

PARAMS = StdioServerParameters(command=sys.executable, args=["course_server.py"])

async def _list_tools():
    async with Client(PARAMS) as client:
        return (await client.list_tools()).tools

async def _call_tool(name, arguments):
    async with Client(PARAMS) as client:
        result = await client.call_tool(name, arguments)
        return "\n".join(b.text for b in result.content if hasattr(b, "text"))

def register_mcp_tools(agent):
    """MCP 的工具描述（名称/说明/inputSchema）与 function calling 的 Schema 几乎同构，换个外壳即可"""
    for t in asyncio.run(_list_tools()):
        schema = {"type": "function",
                  "function": {"name": t.name, "description": t.description or "", "parameters": t.input_schema}}
        def func(_name=t.name, **kwargs):
            text = asyncio.run(_call_tool(_name, kwargs))
            try:
                return json.loads(text)             # 服务器返回的是 JSON 文本，解开后交给 Agent 统一序列化
            except json.JSONDecodeError:
                return {"text": text}
        agent.register(func, schema)
