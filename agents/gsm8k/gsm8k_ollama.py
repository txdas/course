#!/usr/bin/env python3
"""用 Ollama 本地模型跑 GSM8K（仅依赖 Python 标准库，Python 3.8+）。

冒烟测试:  python gsm8k_ollama.py --limit 10
完整测试:  python gsm8k_ollama.py
思考模式:  python gsm8k_ollama.py --think --limit 10
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path

DATA_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
            "master/grade_school_math/data/test.jsonl")

SYSTEM = ("You are a careful math solver. Reason step by step, concisely. "
          "End your reply with a final line in exactly this format: #### <number>")

NUM = r"-?\$?\s*-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def to_decimal(text):
    try:
        return Decimal(re.sub(r"[,$\s]", "", text).rstrip("."))
    except InvalidOperation:
        return None


def extract_answer(text):
    """按可靠程度依次尝试: #### > \\boxed{} > 'answer is' > 最后一个数字。"""
    patterns = [
        ("hash", rf"####\s*\**\s*({NUM})"),
        ("boxed", rf"\\boxed\{{\s*\\?({NUM})"),
        ("phrase", rf"(?i:answer is)\s*:?\s*\**\s*({NUM})"),
        ("last_number", rf"({NUM})"),
    ]
    text = text.replace("{,}", ",")
    for method, pattern in patterns:
        found = re.findall(pattern, text)
        if found:
            return to_decimal(found[-1]), method
    return None, "none"


def load_data(path):
    path = Path(path)
    if not path.exists():
        print(f"下载 GSM8K 测试集 -> {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            content = r.read()
        path.write_bytes(content)
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chat(args, question):
    payload = {
        "model": args.model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": question}],
        "stream": False,
        "think": args.think,  # 原生 /api/chat 接口才能可靠传这个开关
        "options": {"temperature": 0, "seed": 42,
                    "num_ctx": args.num_ctx, "num_predict": args.num_predict},
    }
    req = urllib.request.Request(
        args.host.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        return json.load(r)


def solve(args, idx, item):
    start = time.time()
    resp = chat(args, item["question"])
    msg = resp["message"]
    content = msg.get("content", "")
    pred, method = extract_answer(content)
    gold = to_decimal(item["answer"].split("####")[-1])
    return {
        "idx": idx,
        "question": item["question"],
        "gold": str(gold),
        "pred": None if pred is None else str(pred),
        "correct": pred is not None and pred == gold,
        "extract": method,
        "truncated": resp.get("done_reason") == "length",
        "latency": round(time.time() - start, 2),
        "eval_count": resp.get("eval_count", 0),
        "eval_ns": resp.get("eval_duration", 0),
        "thinking": msg.get("thinking", ""),
        "response": content,
    }


def main():
    p = argparse.ArgumentParser(description="GSM8K x Ollama")
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--data", default="data/gsm8k_test.jsonl")
    p.add_argument("--limit", type=int, help="只跑前 N 条，冒烟测试用 10")
    p.add_argument("--think", action="store_true", help="开启思考模式（慢很多）")
    p.add_argument("--num-predict", type=int, help="默认: 1024，思考模式 8192")
    p.add_argument("--num-ctx", type=int, help="默认: 4096，思考模式 12288")
    p.add_argument("--workers", type=int, default=1,
                   help="并发数，需配合服务端 OLLAMA_NUM_PARALLEL")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--outdir", default="results")
    p.add_argument("--fresh", action="store_true", help="忽略已有结果，重新跑")
    args = p.parse_args()
    args.num_predict = args.num_predict or (8192 if args.think else 1024)
    args.num_ctx = args.num_ctx or (12288 if args.think else 4096)

    data = load_data(args.data)
    if args.limit:
        data = data[:args.limit]

    tag = "{}_{}_{}".format(re.sub(r"[^\w.-]", "-", args.model),
                            "think" if args.think else "nothink",
                            f"n{len(data)}")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    detail = outdir / f"{tag}.jsonl"
    if args.fresh and detail.exists():
        detail.unlink()

    # 断点续跑: 读取已完成的题目
    done = {}
    if detail.exists():
        for line in detail.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                done[row["idx"]] = row
            except (json.JSONDecodeError, KeyError):
                pass  # 中断时可能留下半行，丢弃后重跑该题
        detail.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                  for r in done.values()), encoding="utf-8")
    todo = [(i, x) for i, x in enumerate(data) if i not in done]
    print(f"模型={args.model} think={args.think} 总数={len(data)} "
          f"已完成={len(done)} 待跑={len(todo)}")

    errors = 0
    wall = time.time()
    with detail.open("a", encoding="utf-8") as f, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(solve, args, i, x): i for i, x in todo}
        try:
            for n, fut in enumerate(as_completed(futures), 1):
                try:
                    row = fut.result()
                except (urllib.error.URLError, OSError, KeyError,
                        json.JSONDecodeError) as e:
                    errors += 1
                    body = e.read().decode(errors="ignore") if isinstance(
                        e, urllib.error.HTTPError) else ""
                    print(f"[{n}/{len(todo)}] #{futures[fut]} 请求失败: {e} {body}")
                    continue
                done[row["idx"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                acc = sum(r["correct"] for r in done.values()) / len(done)
                print(f"[{n}/{len(todo)}] #{row['idx']} "
                      f"{'✓' if row['correct'] else '✗'} "
                      f"pred={row['pred']} gold={row['gold']} "
                      f"{row['latency']}s acc={acc:.2%}"
                      + (" [截断]" if row["truncated"] else ""))
        except KeyboardInterrupt:
            for fut in futures:
                fut.cancel()
            print("\n已中断，重新运行同一命令即可续跑。")
            sys.exit(130)

    if not done:
        sys.exit("没有任何成功结果，请检查 Ollama 服务和模型名。")

    rows = list(done.values())
    correct = sum(r["correct"] for r in rows)
    tokens = sum(r["eval_count"] for r in rows)
    seconds = sum(r["eval_ns"] for r in rows) / 1e9
    summary = {
        "model": args.model,
        "think": args.think,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "total": len(data),
        "completed": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4),
        "truncated": sum(r["truncated"] for r in rows),
        "fallback_extract": sum(r["extract"] != "hash" for r in rows),
        "avg_latency_s": round(sum(r["latency"] for r in rows) / len(rows), 2),
        "tokens_per_s": round(tokens / seconds, 1) if seconds else None,
        "errors_this_run": errors,
        "wall_time_this_run_s": round(time.time() - wall, 1),
    }
    (outdir / f"{tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    wrong = [r for r in rows if not r["correct"]]
    (outdir / f"{tag}_wrong.json").write_text(
        json.dumps(sorted(wrong, key=lambda r: r["idx"]),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== 汇总 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(rows) < len(data):
        print(f"还有 {len(data) - len(rows)} 条未完成，重新运行即可补跑。")


if __name__ == "__main__":
    main()
