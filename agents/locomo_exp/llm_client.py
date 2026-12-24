from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ollama import Client
from openai import OpenAI


def count_tokens_approx(text: str) -> int:
    """无额外依赖时的轻量 Token 估算；接入 tiktoken 后可替换为精确计数。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk * 1.5 + other / 4.0) + 1


class LLMClient:

    def __init__(self) -> None:
        pass

    def chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class CachedOpenAIClient(LLMClient):
    def __init__(
        self,
        model: str,
        cache_dir: str | Path = "cache/llm_responses",
        temperature: float = 0.0,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY", "ollama"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
            timeout=120.0,
        )

    def _cache_key(self, messages: list[dict[str, str]], response_format: dict[str, Any] | None) -> Path:
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "messages": messages,
                "response_format": response_format,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cache_path = self._cache_key(messages, response_format)
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        resp = self.client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        usage = resp.usage

        prompt_tokens = int(usage.prompt_tokens) if usage else sum(count_tokens_approx(m["content"]) for m in messages)
        completion_tokens = int(usage.completion_tokens) if usage else count_tokens_approx(content)

        result = {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result


class CachedOllamaClient(LLMClient):
    def __init__(
        self,
        model: str,
        cache_dir: str | Path = "cache/llm_responses",
        temperature: float = 0.0,
        base_url: str | None = None,
        api_key: str | None = None,
        num_ctx: int = 32768,
        num_predict: int = 1024,
        think: bool | str = False,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.think = think
        self.options = {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "seed": seed,
        }

        # 原生接口的地址不带 /v1
        host = base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        host = host.rstrip("/").removesuffix("/v1")
        api_key = api_key or os.getenv("OLLAMA_API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = Client(host=host, headers=headers, timeout=120.0)

    @staticmethod
    def _to_format(response_format: dict[str, Any] | None) -> str | dict | None:
        """把 OpenAI 风格的 response_format 转成 Ollama 的 format。"""
        if response_format is None:
            return None
        kind = response_format.get("type")
        if kind == "text":
            return None
        if kind == "json_object":
            return "json"
        if kind == "json_schema":
            return response_format["json_schema"]["schema"]
        raise ValueError(f"不支持的 response_format: {response_format}")

    def _cache_key(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None,
    ) -> Path:
        payload = json.dumps(
            {
                "api": "ollama-native",  # 避免误用旧接口的缓存
                "model": self.model,
                "options": self.options,
                "think": self.think,
                "messages": messages,
                "response_format": response_format,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cache_path = self._cache_key(messages, response_format)
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        fmt = self._to_format(response_format)
        resp = self.client.chat(
            model=self.model,
            messages=messages,
            format=fmt,
            think=self.think,
            options=self.options,
        )
        content = resp.message.content or ""

        prompt_tokens = resp.prompt_eval_count
        if prompt_tokens is None:
            prompt_tokens = sum(count_tokens_approx(m["content"]) for m in messages)
        completion_tokens = resp.eval_count
        if completion_tokens is None:
            completion_tokens = count_tokens_approx(content)

        result = {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "done_reason": resp.done_reason,
        }

        # 空回复或非法 JSON 不写缓存，避免错误结果被一直复用
        cacheable = bool(content)
        if cacheable and fmt is not None:
            try:
                json.loads(content)
            except json.JSONDecodeError:
                cacheable = False
        if cacheable:
            cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result
