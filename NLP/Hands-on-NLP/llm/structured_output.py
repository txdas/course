# structured_output.py
import json, re
import jsonschema
from .llm_backend import chat

def extract_json(text: str) -> dict:
    """从模型输出中提取 JSON：优先找 ```json 代码块，否则取第一个 { 到最后一个 }。"""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = m.group(1) if m else None
    if candidate is None:
        i, j = text.find("{"), text.rfind("}")
        if i == -1 or j <= i:
            raise ValueError("输出中没有找到 JSON 对象")
        candidate = text[i:j + 1]
    return json.loads(candidate)            # 解析失败会抛出 json.JSONDecodeError（ValueError 的子类）

def structured_call(messages, schema: dict, max_retries: int = 3):
    """返回 (数据, 实际调用次数)。校验失败时把错误反馈给模型，要求其修正。"""
    msgs = list(messages)
    last_err = None
    for attempt in range(1, max_retries + 2):
        # 首次用确定性输出；重试时略加随机，避免模型原样重复同一个错误
        raw = chat(msgs, temperature=0.0 if attempt == 1 else 0.3)
        try:
            data = extract_json(raw)
            jsonschema.validate(data, schema)
            return data, attempt
        except (ValueError, jsonschema.ValidationError) as e:
            last_err = getattr(e, "message", str(e))
            msgs += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content":
                    f"你上一次的输出不合规：{last_err}\n请只输出一个符合要求的 JSON 对象，不要输出任何其他文字。"},
            ]
    raise RuntimeError(f"重试 {max_retries} 次后仍不合规，最后一次错误：{last_err}")