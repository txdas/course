# backends.py —— 把"怎么调模型"藏在统一接口后面：Agent 只认 chat(messages, tools) -> LLMReply
import os, re, json, copy, itertools
from dataclasses import dataclass, field

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str            # 统一用 JSON 字符串；本地模型解析出 dict 后也会转成字符串

@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    parse_error: str | None = None   # 本地模型输出了格式错误的调用时，写在这里


class OpenAIBackend:
    """兼容 OpenAI 接口的 API 版。密钥/地址/模型名全部来自环境变量（见 9.2.6）"""
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.environ["LLM_API_KEY"])
        self.model = os.environ["LLM_MODEL"]

    def chat(self, messages, tools=None):
        extra = {"tools": tools, "tool_choice": "auto"} if tools else {}
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0, **extra)
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments) for tc in (msg.tool_calls or [])]
        return LLMReply(msg.content or "", calls)


class HFBackend:
    """Hugging Face 本地模型版。设备与精度选择、chat template 用法同 9.2.6"""
    TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

    def __init__(self, model_name=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        name = model_name or os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        else:
            self.device, dtype = "cpu", torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        # 新版 transformers 中 torch_dtype 可能更名为 dtype，请按警告调整（请核实）
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()
        self._ids = itertools.count(1)

    @staticmethod
    def _to_hf(messages):
        """Agent 内部用 OpenAI 格式（arguments 是字符串）；Qwen 模板要的是 dict，这里转换"""
        msgs = copy.deepcopy(messages)
        for m in msgs:
            for tc in m.get("tool_calls", []):
                fn = tc["function"]
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
        return msgs

    def chat(self, messages, tools=None, max_new_tokens=256):
        inputs = self.tok.apply_chat_template(
            self._to_hf(messages), tools=tools, add_generation_prompt=True,
            return_tensors="pt", return_dict=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        calls = []
        for raw in self.TOOL_CALL_RE.findall(text):
            try:
                obj = json.loads(raw)
                args = obj.get("arguments", {})
                args = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                calls.append(ToolCall(f"call_{next(self._ids)}", obj["name"], args))
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                return LLMReply(content=text, parse_error=raw[:80])
        return LLMReply(self.TOOL_CALL_RE.sub("", text).strip(), calls)


def make_backend():
    """环境变量 BACKEND=api | local 切换，默认 api"""
    return HFBackend() if os.getenv("BACKEND", "api") == "local" else OpenAIBackend()
