# tools.py —— 课程助教的四个工具、参数 Schema、统一执行入口
import json
import datetime as dt
from jsonschema import validate, ValidationError  # pip install jsonschema

SYSTEM_PROMPT = (
    "你是校园课程助教小助手。凡是涉及今天的日期、作业截止时间、课表、成绩计算、课程资料的问题，"
    "必须先调用工具获取信息，不要凭记忆回答。如果用户没有提供调用工具所需的信息（例如缺少某项成绩），"
    "请先向用户追问，不要自行编造参数。"
)

# ---------- 模拟数据（真实系统中应来自教务系统或数据库） ----------
def _day(offset: int) -> str:
    """距今天 offset 天的日期。用相对日期，保证示例每次运行都有"今天截止"的作业"""
    return (dt.date.today() + dt.timedelta(days=offset)).isoformat()

COURSES = {
    "自然语言处理": {
        "schedule": "周二 3-4 节、周四 1-2 节，教学楼B304",
        "assignments": [
            {"name": "实验3：词向量训练", "due": _day(0)},
            {"name": "实验4：实现 Transformer 编码器", "due": _day(6)},
        ],
        "grading": {"平时": 0.2, "实验": 0.3, "期末": 0.5},
    },
    "机器学习": {
        "schedule": "周一 5-6 节，教学楼A201",
        "assignments": [{"name": "作业2：逻辑回归推导", "due": _day(2)}],
        "grading": {"平时": 0.3, "期中": 0.2, "期末": 0.5},
    },
}

MATERIALS = [
    {"title": "第5章 Transformer 讲义",
     "text": "Transformer 由编码器与解码器堆叠而成，核心是自注意力机制：每个位置通过查询、键、值向量与其他位置交互；位置编码用于注入顺序信息。"},
    {"title": "第6章 大模型与对齐",
     "text": "指令微调让模型学会遵循指令，RLHF 与 DPO 利用偏好数据让模型输出更符合人类期望。"},
    {"title": "第8章 提示工程",
     "text": "思维链提示让模型先写推理步骤再给答案；ReAct 把推理与工具调用交替进行。"},
    {"title": "实验4 说明",
     "text": "实验4 要求实现 Transformer 编码器，包括多头自注意力、前馈网络、残差连接与层归一化，提交 PyTorch 代码与实验报告。"},
]

# ---------- 四个工具函数 ----------
def get_current_date() -> dict:
    today = dt.date.today()
    return {"date": today.isoformat(), "weekday": "周" + "一二三四五六日"[today.weekday()]}

def query_course_info(course_name: str, info_type: str) -> dict:
    course = COURSES.get(course_name)
    if course is None:  # 出错时返回"可读的错误信息"，让模型有机会自我纠正
        return {"error": f"未找到课程《{course_name}》，可选课程：{list(COURSES)}"}
    if info_type == "schedule":
        return {"course": course_name, "schedule": course["schedule"]}
    return {"course": course_name, "assignments": course["assignments"]}

def calculate_grade(course_name: str, scores: dict) -> dict:
    course = COURSES.get(course_name)
    if course is None:
        return {"error": f"未找到课程《{course_name}》，可选课程：{list(COURSES)}"}
    weights = course["grading"]
    missing = [k for k in weights if k not in scores]
    if missing:  # 不替用户补数据：把缺失项和规则一起告诉模型，由它去追问
        return {"error": f"缺少成绩项 {missing}；该课程成绩构成为 {weights}"}
    total = sum(weights[k] * scores[k] for k in weights)
    return {"course": course_name, "weights": weights, "total": round(total, 2)}

def search_course_materials(query: str, top_k: int = 2) -> dict:
    # 最朴素的检索：统计查询中的相邻两字（bigram）在文档里出现了几个。9.4 节会换成向量检索
    grams = {query[i:i + 2] for i in range(len(query) - 1)}
    scored = []
    for doc in MATERIALS:
        text = doc["title"] + doc["text"]
        scored.append((sum(g in text for g in grams), doc))
    scored.sort(key=lambda x: -x[0])
    hits = [d for s, d in scored[:top_k] if s > 0]
    return {"results": hits} if hits else {"results": [], "note": "没有找到相关资料"}

TOOL_FUNCS = {
    "get_current_date": get_current_date,
    "query_course_info": query_course_info,
    "calculate_grade": calculate_grade,
    "search_course_materials": search_course_materials,
}

# ---------- 工具描述（OpenAI 格式，HF 的 chat template 也接受这种格式） ----------
TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "get_current_date",
        "description": "获取今天的日期和星期。当问题涉及'今天''本周''还有几天'等相对时间时，必须先调用它。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "query_course_info",
        "description": "查询某门课程的上课时间地点（schedule）或作业截止日期（deadlines）。",
        "parameters": {
            "type": "object",
            "properties": {
                "course_name": {"type": "string", "description": "课程全称，如'自然语言处理'、'机器学习'"},
                "info_type": {"type": "string", "enum": ["schedule", "deadlines"],
                              "description": "schedule 表示课表；deadlines 表示作业截止日期"},
            },
            "required": ["course_name", "info_type"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "calculate_grade",
        "description": "按课程的成绩构成规则计算总评成绩。必须提供该课程所有成绩项，缺失时不要猜测，先问用户。",
        "parameters": {
            "type": "object",
            "properties": {
                "course_name": {"type": "string", "description": "课程全称"},
                "scores": {"type": "object",
                           "description": "各成绩项的百分制分数，键为成绩项名称，如 {\"平时\": 90, \"实验\": 85, \"期末\": 80}",
                           "additionalProperties": {"type": "number", "minimum": 0, "maximum": 100}},
            },
            "required": ["course_name", "scores"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "search_course_materials",
        "description": "在课程讲义和实验说明中检索与问题相关的内容，用于回答课程知识类问题。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词或短句"},
                "top_k": {"type": "integer", "description": "返回条数，默认2", "minimum": 1, "maximum": 5},
            },
            "required": ["query"], "additionalProperties": False}}},
]
SCHEMA_BY_NAME = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS_SCHEMA}

# ---------- 统一执行入口：永远返回字符串，任何错误都变成可读信息 ----------
def run_tool(name: str, arguments) -> str:
    """arguments 可以是 JSON 字符串（API 返回）或 dict（本地模型解析后）"""
    def err(msg): return json.dumps({"error": msg}, ensure_ascii=False)
    if name not in TOOL_FUNCS:
        return err(f"不存在名为 {name} 的工具，可用工具：{list(TOOL_FUNCS)}")
    try:
        args = json.loads(arguments or "{}") if isinstance(arguments, str) else dict(arguments)
        validate(args, SCHEMA_BY_NAME[name])          # 模型给的参数是"不可信输入"，必须校验
        return json.dumps(TOOL_FUNCS[name](**args), ensure_ascii=False)
    except json.JSONDecodeError as e:
        return err(f"参数不是合法 JSON：{e}")
    except ValidationError as e:
        return err(f"参数校验失败：{e.message}")
    except Exception as e:                            # 兜底：工具内部异常也不能让循环崩溃
        return err(f"工具执行异常：{type(e).__name__}: {e}")

if __name__ == "__main__":
    print(run_tool("get_current_date", "{}"))
    print(run_tool("query_course_info", '{"course_name": "自然语言处理", "info_type": "deadlines"}'))
    print(run_tool("calculate_grade", '{"course_name": "自然语言处理", "scores": {"平时": 90, "实验": 85}}'))
    print(run_tool("query_course_info", {"course_name": "自然语言处理", "info_type": "exam"}))
    print(run_tool("search_course_materials", '{"query": "实验4要求什么"}'))
    print(run_tool("weather", "{}"))
