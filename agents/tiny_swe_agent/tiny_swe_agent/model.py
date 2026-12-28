"""模型层：只支持 OpenAI Chat Completions 协议。

Ollama、vLLM、LM Studio、各类云厂商都兼容这个协议，所以只需要换 base_url：
    Ollama : http://localhost:11434/v1   (api_key 随便填)
    OpenAI : https://api.openai.com/v1

注意：本实现不使用 function calling，只读取普通文本回复，
动作由 agent.py 用正则从回复里解析。这样对任何模型都通用，
也最容易让学生看清"智能体 = 循环 + 文本协议"。
"""
from __future__ import annotations

import os
import re

from openai import OpenAI

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama 的 OpenAI 兼容端点

# 部分推理模型（qwen3、deepseek-r1 等）会把思考过程放进 <think> 标签，
# 保留在历史里既浪费上下文又会干扰格式解析，这里直接剔除。
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class OpenAIChatModel:
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
        timeout: float = 600.0,
        max_retries: int = 3,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.client = OpenAI(
            base_url=base_url or os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL),
            api_key=api_key or os.getenv("OPENAI_API_KEY", "ollama"),
            timeout=timeout,
            max_retries=max_retries,  # SDK 自带指数退避重试，处理 429/5xx
        )
        # 累计统计，写进轨迹文件，方便比较不同配置的成本
        self.stats = {"n_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def query(self, messages: list[dict]) -> dict:
        """发送完整对话历史，返回 {"content": str, "finish_reason": str}。"""
        kwargs: dict = {"model": self.model_name, "messages": messages}
        if self.temperature is not None:  # 少数模型不接受 temperature，可传 None 省略
            kwargs["temperature"] = self.temperature
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        content = _THINK_RE.sub("", choice.message.content or "").strip()

        self.stats["n_calls"] += 1
        if resp.usage:
            self.stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.stats["completion_tokens"] += resp.usage.completion_tokens or 0
        return {"content": content, "finish_reason": choice.finish_reason}
