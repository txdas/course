# mcp_client_demo.py —— 极简 MCP 客户端：启动服务器子进程、列出工具、调用工具
import asyncio, sys
from mcp import Client, StdioServerParameters     # mcp 1.x 中为 ClientSession + stdio_client，见表9-3

async def main():
    params = StdioServerParameters(command=sys.executable, args=["course_server.py"])
    async with Client(params) as client:
        listed = await client.list_tools()
        for t in listed.tools:
            print("工具：", t.name, "|", (t.description or "").splitlines()[0])
            print("  参数 Schema：", t.input_schema)
        result = await client.call_tool("query_course_info",
                                        {"course_name": "自然语言处理", "info_type": "deadlines"})
        print("调用结果：", result.content[0].text)

asyncio.run(main())
