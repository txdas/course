# course_server.py —— 把课程助教的工具封装成 MCP 服务器（以 mcp 2.x 为例）
from mcp.server.mcpserver import MCPServer      # mcp 1.x 中为 from mcp.server.fastmcp import FastMCP
import tools                                    # 直接复用 9.2 的工具函数

server = MCPServer("course-assistant")

@server.tool()
def get_current_date() -> dict:
    """获取今天的日期和星期。涉及'今天''本周'等相对时间时先调用。"""
    return tools.get_current_date()

@server.tool()
def query_course_info(course_name: str, info_type: str) -> dict:
    """查询课程的课表（info_type='schedule'）或作业截止日期（info_type='deadlines'）。

    Args:
        course_name: 课程全称，如"自然语言处理"
        info_type: schedule 或 deadlines
    """
    return tools.query_course_info(course_name, info_type)

if __name__ == "__main__":
    server.run(transport="stdio")               # 通过标准输入输出与客户端通信
