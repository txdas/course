"""
NIAH (Needle-in-a-Haystack) 评测脚本 — OpenAI SDK 调用 Ollama 版本
依赖: pip install openai

用法示例：
    python niah_openai_ollama.py \
        --base_url http://localhost:11434/v1 \
        --model gemma4:e2b \
        --haystack_file background.txt \
        --context_tokens 8192 \
        --depths 0.1 0.3 0.5 0.7 0.9 \
        --needle "The secret passkey is BLUE-ORCHID-7391."
"""

import argparse
import os
import random
import time
import traceback
from pathlib import Path

from openai import OpenAI


def load_haystack(path: str) -> list[str]:
    """读取背景文本，返回按段落/句子切分的列表。"""
    text = Path(path).read_text(encoding="utf-8")
    units = [u.strip() for u in text.splitlines() if u.strip()]
    return units


def build_haystack(units: list[str], target_tokens: int, chars_per_token: float = 4.0) -> str:
    """将 units 循环拼接，直到达到目标 token 数（粗略估算）。"""
    target_chars = int(target_tokens * chars_per_token)
    rng = random.Random(42)
    shuffled = units.copy()
    rng.shuffle(shuffled)

    haystack_parts = []
    total_chars = 0
    i = 0
    while total_chars < target_chars:
        part = shuffled[i % len(shuffled)]
        haystack_parts.append(part)
        total_chars += len(part) + 1
        i += 1
    return "\n".join(haystack_parts)[:target_chars]


def insert_needle(haystack: str, needle: str, depth: float) -> str:
    """在 haystack 的指定深度（0.0~1.0）插入 needle。"""
    if not haystack:
        return needle
    pos = int(len(haystack) * depth)
    while pos < len(haystack) and haystack[pos] not in (" ", "\n"):
        pos += 1
    return haystack[:pos] + "\n" + needle + "\n" + haystack[pos:]


def build_prompt(haystack: str, question: str) -> str:
    return (
        f"{haystack}\n\n---\n"
        f"Based on the text above: {question}\n"
        "Reply with ONLY the answer, nothing else.\n"
        "Answer:"
    )

def score(response: str, answer: str) -> dict:
    norm = lambda s: "".join(c for c in s.lower() if c.isalnum())
    return {
        "exact": response.strip().strip("\"'`*.。 ") == answer,
        "substring": norm(answer) in norm(response),
    }


def call_ollama_via_openai(
    client: OpenAI,
    model: str,
    prompt: str,
    num_ctx: int,
    temperature: float = 0.0,
    max_tokens: int = 128,
) -> str:
    """通过 OpenAI 兼容接口调用 Ollama chat，并透传 options.num_ctx。"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="none",
    )
    # 打印实际输入长度，用来核对是否被截断
    print(f"[prompt_tokens={response.usage.prompt_tokens}]", end=" ")
    content = response.choices[0].message.content or ""
    return content.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_url",
        default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        help="Ollama OpenAI 兼容地址（默认: http://localhost:11434/v1）",
    )
    parser.add_argument("--api_key", default=os.environ.get("OLLAMA_API_KEY", "ollama"))
    parser.add_argument("--model", required=True, help="Ollama 模型名")
    parser.add_argument("--haystack_file", required=True, help="背景文本文件路径")
    parser.add_argument("--needle", required=True, help="要植入的秘密短语")
    parser.add_argument("--answer", required=True, help="标准答案")
    parser.add_argument("--question", default="What is the secret passkey?",help="针对 needle 的提问")
    parser.add_argument("--context_tokens", type=int, default=8192, help="目标上下文 token 数（会用于透传 num_ctx）")
    parser.add_argument("--depths", type=float, nargs="+",
                        default=[0.1, 0.3, 0.5, 0.7, 0.9],help="植入深度列表（0.0~1.0）")
    parser.add_argument("--timeout", type=float, default=1800.0,help="单次请求超时秒数")

    args = parser.parse_args()
    if args.answer not in args.needle:
        raise SystemExit("--answer 必须包含在 --needle 里")

    units = load_haystack(args.haystack_file)
    if not units:
        raise SystemExit("背景文本为空，请检查 haystack_file。")

    base_haystack = build_haystack(units, args.context_tokens)
    num_ctx = args.context_tokens + 512

    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    print(f"接口地址: {args.base_url}")
    print(f"模型: {args.model}")
    print(f"目标上下文: ~{args.context_tokens} tokens (num_ctx={num_ctx})")
    print(f"针: {args.needle!r}")
    print(f"深度: {args.depths}\n")

    results = []
    for depth in args.depths:
        print(f"→ 深度 {depth:.2f} ...", end=" ", flush=True)
        haystack_with_needle = insert_needle(base_haystack, args.needle, depth)

        prompt = build_prompt(haystack_with_needle, args.question)
        t0 = time.time()
        try:
            response = call_ollama_via_openai(
                client=client,
                model=args.model,
                prompt=prompt,
                num_ctx=num_ctx,
            )
            elapsed = time.time() - t0
            sc = score(response, args.answer)
            results.append({
                "depth": depth,
                "exact": sc["exact"],
                "substring": sc["substring"],
                "elapsed": elapsed,
            })
            status = "EXACT" if sc["exact"] else ("SUBSTR" if sc["substring"] else "MISS")
            print(f"{status} ({elapsed:.1f}s)")
            if status == "MISS":
                print(f"   模型输出: {response[:200]!r}")
        except Exception as e:
            elapsed = time.time() - t0
            traceback.print_exc()
            print(f"ERROR ({elapsed:.1f}s): {e}")
            results.append({"depth": depth, "exact": None, "substring": None, "elapsed": elapsed})


    print("\n" + "=" * 50)
    valid = [r for r in results if r["exact"] is not None]
    if not valid:
        raise SystemExit("所有请求都失败了，无法计算准确率。")
    exact_acc = sum(r["exact"] for r in valid) / len(valid)
    substr_acc = sum(r["substring"] for r in valid) / len(valid)
    print(f"精确匹配率 (Exact Match):     {exact_acc:.1%}")
    print(f"子串命中率 (Substring Match): {substr_acc:.1%}")
    print("\n逐深度结果:")
    for r in results:
        print(
            f"  depth={r['depth']:.2f}  exact={r['exact']}  "
            f"substr={r['substring']}  time={r['elapsed']:.1f}s"
        )


if __name__ == "__main__":
    main()
