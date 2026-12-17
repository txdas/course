# framework_agent.py —— 用 smolagents 重写课程助教的核心功能（smolagents 1.26.0 实测；接口请核实）
import os, json
from smolagents import ToolCallingAgent, tool, OpenAIServerModel, TransformersModel
import tools as T                                  # 复用 9.2 的工具逻辑

@tool
def get_current_date() -> str:
    """获取今天的日期和星期。涉及"今天""本周"等相对时间时先调用。"""
    return json.dumps(T.get_current_date(), ensure_ascii=False)

@tool
def query_course_info(course_name: str, info_type: str) -> str:
    """查询课程的课表或作业截止日期。

    Args:
        course_name: 课程全称，如"自然语言处理"
        info_type: schedule 表示课表，deadlines 表示作业截止日期
    """
    return json.dumps(T.query_course_info(course_name, info_type), ensure_ascii=False)

@tool
def calculate_grade(course_name: str, scores: dict) -> str:
    """按课程成绩构成计算总评。必须提供所有成绩项，缺失时先问用户。

    Args:
        course_name: 课程全称
        scores: 各成绩项的百分制分数，如 {"平时": 90, "实验": 85, "期末": 80}
    """
    return json.dumps(T.calculate_grade(course_name, scores), ensure_ascii=False)

@tool
def search_course_materials(query: str, top_k: int = 2) -> str:
    """检索课程讲义和实验说明。

    Args:
        query: 检索关键词或短句
        top_k: 返回条数
    """
    return json.dumps(T.search_course_materials(query, top_k), ensure_ascii=False)


def make_model():
    """BACKEND=api | local 切换；密钥等仍然只从环境变量读取"""
    if os.getenv("BACKEND", "api") == "local":
        # device_map="auto" 需要安装 accelerate；纯 CPU 环境可去掉该参数
        return TransformersModel(model_id=os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
                                 device_map="auto", max_new_tokens=512)
    return OpenAIServerModel(model_id=os.environ["LLM_MODEL"],
                             api_base=os.getenv("LLM_BASE_URL"), api_key=os.environ["LLM_API_KEY"])


if __name__ == "__main__":
    agent = ToolCallingAgent(
        tools=[get_current_date, query_course_info, calculate_grade, search_course_materials],
        model=make_model(), max_steps=6)
    print(agent.run("今天有没有作业要交？"))
