# fc_hf.py —— 用 Hugging Face 本地模型 + chat template 完成 function calling
import os, re, json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tools import TOOLS_SCHEMA, SYSTEM_PROMPT, run_tool

MODEL_NAME = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")  # 想要更稳可换 3B / 7B

# ---------- 设备与精度：CPU 用 float32，GPU/MPS 用半精度 ----------
if torch.cuda.is_available():
    device, dtype = "cuda", torch.bfloat16      # 老显卡不支持 bfloat16 时改 torch.float16
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16        # Apple Silicon
else:
    device, dtype = "cpu", torch.float32

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 注意：新版 transformers 中 torch_dtype 参数可能更名为 dtype，遇到警告请按提示修改（请核实）
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device)
model.eval()


def generate(messages, max_new_tokens=256):
    """把消息 + 工具描述渲染成提示词，生成一段文本"""
    inputs = tokenizer.apply_chat_template(
        messages, tools=TOOLS_SCHEMA,          # 关键：工具描述通过模板注入提示词
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------- 解析模型输出里的调用意图 ----------
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

def parse_tool_calls(text):
    """返回 (合法调用列表, 格式错误列表)。一段输出里可以有多个 <tool_call>，即并行调用"""
    calls, errors = [], []
    for raw in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw)
            args = obj.get("arguments", {})
            if isinstance(args, str):           # 个别情况下模型会把参数写成字符串
                args = json.loads(args)
            calls.append({"name": obj["name"], "arguments": args})
        except (json.JSONDecodeError, KeyError, TypeError):
            errors.append(raw[:80])
    return calls, errors


def chat_with_tools_local(user_input, messages=None, max_rounds=5, verbose=True):
    if messages is None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": user_input})

    for round_id in range(1, max_rounds + 1):
        text = generate(messages)
        calls, errors = parse_tool_calls(text)

        if errors:                              # 格式错误：告诉模型错在哪，让它重来（小模型常见）
            if verbose:
                print(f"[第{round_id}轮] 调用格式错误：{errors}")
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user",
                             "content": "你上一步的工具调用不是合法 JSON，请严格按格式重新输出。"})
            continue

        if not calls:                           # 没有调用意图 → 最终回答
            messages.append({"role": "assistant", "content": text})
            return text, messages

        # 带调用意图的 assistant 消息：arguments 用 dict（见上文说明）
        messages.append({
            "role": "assistant",
            "content": TOOL_CALL_RE.sub("", text).strip(),
            "tool_calls": [{"type": "function", "function": c} for c in calls],
        })
        for c in calls:
            result = run_tool(c["name"], c["arguments"])
            if verbose:
                print(f"[第{round_id}轮] {c['name']}({c['arguments']}) -> {result}")
            messages.append({"role": "tool", "content": result})  # 模板会把它包进 <tool_response>

    return "（已达到最大轮数，任务未完成。）", messages


if __name__ == "__main__":
    for q in ["今天有没有作业要交？", "实验4要求做什么？"]:
        print(f"\n用户：{q}")
        answer, _ = chat_with_tools_local(q)
        print(f"助教：{answer}")
