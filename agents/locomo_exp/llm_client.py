from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI


def count_tokens_approx(text: str) -> int:
    """无额外依赖时的轻量 Token 估算；接入 tiktoken 后可替换为精确计数。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk * 1.5 + other / 4.0) + 1


class CachedLLMClient:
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
