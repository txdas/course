#!/usr/bin/env python3
"""TextGrad (Yuksekgonul et al., 2024, "TextGrad: Automatic 'Differentiation' via Text")
在 GSM8K 上的提示词优化与评测，使用 Ollama 本地模型（仅标准库实现）。

把"系统提示词"当作可优化的变量，用文字模拟反向传播与梯度下降:
  1. 前向:   任务 LLM 带着当前系统提示词，对一个小批量（默认 3 题）作答。
  2. 损失:   字符串匹配判对错（正确 / 错误）。默认不把标准答案告诉梯度引擎（与论文一致）。
  3. 反向:   对每道题，梯度引擎 LLM 阅读（提示词, 题目, 回答, 评估结果），
             写出"提示词应如何修改"的文字梯度。
  4. 更新:   优化器 LLM 汇总这批题的文字梯度，输出改进后的提示词（TGD 的一步）。
  5. 验证:   新提示词在验证集上评估，准确率低于更新前就回退（论文/官方教程的做法）。
  6. 重复若干步，最后在测试集上比较种子提示词与最终提示词。

与论文的差异: 未实现 TGD 的 momentum；梯度引擎与优化器默认就是同一个 4B 小模型
（论文用的是 GPT-4o 这类强模型），可用 --optimizer-model 换大模型。

依赖: 与 gsm8k_ollama.py 放在同一目录（复用其答案抽取函数）。

冒烟测试:  python textgrad_gsm8k.py --smoke
完整运行:  python textgrad_gsm8k.py --workers 4
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gsm8k_ollama import extract_answer, to_decimal

BASE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"

# 固定的作答格式要求：自动追加在提示词之后，不参与优化
FORMAT_SUFFIX = "\n\nEnd your reply with a final line in exactly this format: #### <number>"

GRAD_TEMPLATE = """You are part of an optimization system that improves a text (the variable). You act as the gradient engine: give concrete, constructive criticism of the variable so that the language model using it performs better on its objective.

The variable is the system prompt of a language model that solves math word problems.
Current value of the variable:
<VARIABLE>
{prompt}
</VARIABLE>

The language model received this conversation:
<CONVERSATION>
<QUESTION>
{question}
</QUESTION>
<RESPONSE>
{response}
</RESPONSE>
</CONVERSATION>

Objective: the final numerical answer of the response should be correct.
Evaluation result of this response: {verdict}

Explain how the variable (the system prompt) could be changed to improve the evaluation result on this and similar problems. Be specific. Do not rewrite the whole prompt and do not solve the problem yourself. Give your feedback inside <FEEDBACK></FEEDBACK> tags."""

STEP_TEMPLATE = """You are part of an optimization system that improves a text (the variable).

Role of the variable: the system prompt of a language model that solves math word problems.
Current value of the variable:
<TEXT>
{prompt}
</TEXT>

Feedback collected from {k} problems; each item says how the variable should change:
<CONTEXT>
{feedback}
</CONTEXT>

Improve the variable using the feedback above. Constraints:
- Keep it general: do not include specific problems or answers.
- Do not mention the final answer line format; it is appended automatically.
- Keep it concise (under 150 words).
Reply with only the improved variable, inside <IMPROVED_VARIABLE></IMPROVED_VARIABLE> tags."""


# ---------------------------------------------------------------- 数据与调用
def load_jsonl(path, name):
    path = Path(path)
    if not path.exists():
        print(f"下载 {name}.jsonl -> {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + f"{name}.jsonl", timeout=60) as r:
            path.write_bytes(r.read())
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def call(args, model, messages, temperature, num_predict, num_ctx, seed=None):
    """调用 Ollama 原生 /api/chat，关闭思考模式；失败重试 3 次。"""
    options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict}
    if seed is not None:
        options["seed"] = seed
    body = json.dumps({"model": model, "messages": messages, "stream": False,
                       "think": False, "options": options}).encode()
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(args.host.rstrip("/") + "/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                return json.load(r)["message"]["content"]
        except (OSError, KeyError, json.JSONDecodeError) as e:  # URLError/HTTPError 都是 OSError
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Ollama 请求失败: {last}")


# ---------------------------------------------------------------- 前向 / 评估
def rollout(args, prompt, idx, item):
    gold = to_decimal(item["answer"].split("####")[-1])
    row = {"idx": idx, "question": item["question"], "gold": str(gold)}
    try:
        content = call(args, args.model,
                       [{"role": "system", "content": prompt + FORMAT_SUFFIX},
                        {"role": "user", "content": item["question"]}],
                       0, args.num_predict, args.num_ctx, seed=42)
    except RuntimeError:
        return {**row, "correct": False, "error": True}
    pred, method = extract_answer(content)
    return {**row, "pred": None if pred is None else str(pred), "correct": pred is not None and pred == gold,
            "error": False, "extract": method, "response": content}


def run_batch(args, prompt, items):
    """items: [(idx, item), ...]；失败请求按答错计。"""
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda t: rollout(args, prompt, t[0], t[1]), items))
    bad = sum(r["error"] for r in rows)
    if bad:
        print(f"  ⚠ {bad} 次请求失败（按答错计），请检查 Ollama 服务")
    return rows


def acc(rows):
    return sum(r["correct"] for r in rows) / len(rows)


# ---------------------------------------------------------------- 反向 / 更新
def shorten(text, limit=1500):
    return text if len(text) <= limit else text[:900] + "\n...[省略]...\n" + text[-500:]


def backward(args, prompt, row):
    """文字梯度: 梯度引擎针对一个样本，给出"提示词该怎么改"的反馈。"""
    verdict = "Correct" if row["correct"] else "Incorrect"
    if not row["correct"] and args.reveal_gold:
        verdict += f" (the reference answer is {row['gold']})"
    msg = GRAD_TEMPLATE.format(prompt=prompt, question=row["question"],
                               response=shorten(row["response"]), verdict=verdict)
    try:
        text = call(args, args.optimizer_model or args.model, [{"role": "user", "content": msg}],
                    args.opt_temperature, 512, args.opt_ctx)
    except RuntimeError:
        return None
    m = re.findall(r"<FEEDBACK>(.*?)</FEEDBACK>", text, re.S)
    return (m[0] if m else text).strip()[:1200] or None


def step_update(args, prompt, grads):
    """TGD 的一步: 优化器 LLM 汇总所有文字梯度，输出改进后的提示词。"""
    feedback = "\n\n".join(f"<ITEM {i}>\n{g}\n</ITEM {i}>" for i, g in enumerate(grads, 1))
    msg = STEP_TEMPLATE.format(prompt=prompt, k=len(grads), feedback=feedback)
    try:
        text = call(args, args.optimizer_model or args.model, [{"role": "user", "content": msg}],
                    args.opt_temperature, 1024, args.opt_ctx)
    except RuntimeError:
        return None
    m = re.findall(r"<IMPROVED_VARIABLE>(.*?)</IMPROVED_VARIABLE>", text, re.S)
    if m:
        new = m[0]
    elif "<IMPROVED_VARIABLE>" in text:  # 结尾被截断
        new = text.split("<IMPROVED_VARIABLE>", 1)[1]
    else:
        return None
    new = new.strip()
    return new if 10 <= len(new) <= 2000 else None


def minibatch(train, step, b, seed):
    """按 epoch 打乱的样本流，取第 step 步的小批量（可断点续跑，且跨 epoch 不重复）。"""
    n, out = len(train), []
    for pos in range((step - 1) * b, step * b):
        ep, off = divmod(pos, n)
        perm = list(range(n))
        random.Random(seed * 131 + ep).shuffle(perm)
        out.append(perm[off])
    return [(i, train[i]) for i in out]


# ---------------------------------------------------------------- 主流程
def main():
    p = argparse.ArgumentParser(description="TextGrad x GSM8K x Ollama")
    p.add_argument("--model", default="qwen3.5:4b", help="任务模型（作答、被优化提示词的模型）")
    p.add_argument("--optimizer-model", help="梯度引擎与优化器模型，默认与 --model 相同")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--train-data", default="data/gsm8k_train.jsonl")
    p.add_argument("--test-data", default="data/gsm8k_test.jsonl")
    p.add_argument("--seed-prompt", default="You will answer a math word problem. Think step by step.")
    p.add_argument("--steps", type=int, default=12, help="更新步数（官方教程 12）")
    p.add_argument("--batch-size", type=int, default=3, help="每步小批量大小（论文 3）")
    p.add_argument("--train-size", type=int, default=100, help="训练样本池大小")
    p.add_argument("--val-size", type=int, default=50, help="验证集大小（用于接受/回退判断）")
    p.add_argument("--strict-accept", action="store_true",
                   help="验证准确率必须严格提高才接受（默认: 不低于更新前即接受，与官方教程一致）")
    p.add_argument("--skip-perfect-batch", action="store_true",
                   help="小批量全对时跳过本步，省调用（默认不跳过，与论文一致）")
    p.add_argument("--reveal-gold", action="store_true",
                   help="梯度引擎可看到标准答案（默认不看，只知道对错）")
    p.add_argument("--opt-temperature", type=float, default=0.0)
    p.add_argument("--opt-ctx", type=int, default=8192)
    p.add_argument("--test-limit", type=int, help="只测前 N 条测试集")
    p.add_argument("--skip-seed-baseline", action="store_true", help="最终评测只测最终提示词")
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-predict", type=int, default=1024)
    p.add_argument("--workers", type=int, default=1, help="并发数，需配合服务端 OLLAMA_NUM_PARALLEL")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="results_textgrad")
    p.add_argument("--fresh", action="store_true", help="忽略已有状态，重新开始")
    p.add_argument("--smoke", action="store_true",
                   help="冒烟预设: 2 步，小批量 2，训练池 8，验证集 8，测试 10 条")
    args = p.parse_args()
    if args.smoke:
        args.steps, args.batch_size, args.train_size, args.val_size, args.test_limit = 2, 2, 8, 8, 10
        args.outdir = args.outdir.rstrip("/") + "_smoke"

    train_all = load_jsonl(args.train_data, "train")
    test = load_jsonl(args.test_data, "test")
    if args.test_limit:
        test = test[:args.test_limit]
    pool = random.Random(args.seed).sample(train_all, min(args.val_size + args.train_size, len(train_all)))
    val = list(enumerate(pool[:args.val_size]))
    train = pool[args.val_size:]
    if not train or not val:
        sys.exit("训练数据不足，请调小 --train-size / --val-size。")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    state_path = outdir / "textgrad_state.json"
    config = {"model": args.model, "optimizer_model": args.optimizer_model or args.model,
              "batch_size": args.batch_size, "train_size": len(train), "val_size": len(val),
              "seed": args.seed, "seed_prompt": args.seed_prompt, "reveal_gold": args.reveal_gold}
    state = {"config": config, "step": 0, "prompt": args.seed_prompt, "val_acc": None,
             "history": [], "rollouts": {"forward": 0, "backward": 0, "update": 0, "val": 0}, "test": {}}
    if state_path.exists() and not args.fresh:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["config"] != config:
            sys.exit("已有状态的配置与当前参数不一致，请加 --fresh 或换 --outdir。")
        print(f"从断点续跑: 已完成 {state['step']} 步，当前验证准确率 {state['val_acc']:.3f}")

    def save():
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    cnt = state["rollouts"]
    t0 = time.time()

    # 种子提示词在验证集上评估
    if state["val_acc"] is None:
        print(f"[init] 在验证集（{len(val)} 题）评估种子提示词")
        state["val_acc"] = acc(run_batch(args, args.seed_prompt, val))
        cnt["val"] += len(val)
        print(f"  验证准确率 {state['val_acc']:.3f}")
        save()

    # 优化循环
    for step in range(state["step"] + 1, args.steps + 1):
        batch = minibatch(train, step, args.batch_size, args.seed)
        rows = run_batch(args, state["prompt"], batch)
        cnt["forward"] += len(batch)
        ok = [r for r in rows if not r["error"]]
        entry = {"step": step, "batch_acc": round(acc(rows), 3)}

        if args.skip_perfect_batch and all(r["correct"] for r in rows):
            entry["outcome"] = "skip_perfect"
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                grads = [g for g in ex.map(lambda r: backward(args, state["prompt"], r), ok) if g]
            cnt["backward"] += len(ok)
            new = step_update(args, state["prompt"], grads) if grads else None
            cnt["update"] += 1 if grads else 0
            if not new:
                entry["outcome"] = "update_failed"
            elif new == state["prompt"]:
                entry["outcome"] = "unchanged"
            else:
                new_val = acc(run_batch(args, new, val))
                cnt["val"] += len(val)
                better = new_val > state["val_acc"] if args.strict_accept else new_val >= state["val_acc"]
                entry.update({"candidate": new, "candidate_val": round(new_val, 3)})
                if better:
                    entry["outcome"] = "accepted"
                    state["prompt"], state["val_acc"] = new, new_val
                else:
                    entry["outcome"] = "reverted"  # 验证集变差，回退到更新前的提示词

        state["step"] = step
        state["history"].append(entry)
        print(f"[step {step}/{args.steps}] 小批量 {entry['batch_acc']:.2f}  {entry['outcome']}"
              + (f" (验证 {entry['candidate_val']:.3f})" if "candidate_val" in entry else "")
              + f"  | 当前验证 {state['val_acc']:.3f}  {time.time() - t0:.0f}s")
        save()

    final = state["prompt"]
    print(f"\n===== 最终提示词（验证准确率 {state['val_acc']:.3f}）=====\n{final}\n")

    # 测试集评测
    to_eval = [("textgrad_final", final)]
    if not args.skip_seed_baseline and final != args.seed_prompt:
        to_eval.append(("seed", args.seed_prompt))
    test_items = list(enumerate(test))
    for name, prompt in to_eval:
        old = state["test"].get(name, {})
        if old.get("total") == len(test) and old.get("prompt") == prompt:
            continue
        print(f"在测试集（{len(test)} 题）评测: {name}")
        rows = run_batch(args, prompt, test_items)
        correct = sum(r["correct"] for r in rows)
        state["test"][name] = {"prompt": prompt, "accuracy": round(100 * correct / len(test), 1),
                               "correct": correct, "total": len(test),
                               "errors": sum(r["error"] for r in rows),
                               "fallback_extract": sum(r.get("extract", "none") != "hash" for r in rows)}
        (outdir / f"test_{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        save()
        print(f"  准确率 {state['test'][name]['accuracy']:.1f}%")

    summary = {"config": config, "args": vars(args), "final_prompt": final,
               "final_val_acc": round(state["val_acc"], 4),
               "steps": state["step"],
               "accepted": sum(h["outcome"] == "accepted" for h in state["history"]),
               "reverted": sum(h["outcome"] == "reverted" for h in state["history"]),
               "rollouts": cnt, "test": state["test"],
               "wall_time_this_run_s": round(time.time() - t0, 1)}
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print("\n===== 测试集结果 =====")
    for name, v in state["test"].items():
        print(f"{v['accuracy']:5.1f}%  {name}")
    print(f"接受 {summary['accepted']} 步，回退 {summary['reverted']} 步，结果见 {outdir}/")


if __name__ == "__main__":
    main()
