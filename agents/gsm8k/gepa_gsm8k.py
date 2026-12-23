#!/usr/bin/env python3
"""GEPA (Agrawal et al., 2025, "GEPA: Reflective Prompt Evolution Can Outperform
Reinforcement Learning") 在 GSM8K 上的提示词进化与评测，使用 Ollama 本地模型。

算法（对应论文 Algorithm 1/2，仅标准库实现）:
  1. 把训练数据拆成 D_feedback（采样小批量、产生反思素材）和 D_pareto（逐题记录每个候选的得分）。
  2. 候选池从种子提示词开始；对每道 D_pareto 题，记录得分最高的候选集合（Pareto 前沿），
     剔除被支配的候选，按"出现在前沿的题数"为权重采样一个父代。
  3. 在 D_feedback 上取小批量，用父代提示词作答，收集 题目 / 回答 / 文字反馈
     （答错时反馈包含标准答案与参考解法）。
  4. 反思：让反思 LLM 阅读上述轨迹，改写出新的提示词（反思式变异）。
  5. 新提示词在同一小批量上得分高于父代才接受，并在 D_pareto 上完整评估后入池；否则丢弃。
  6. 预算（rollout 次数）用完后，取 D_pareto 平均分最高的候选，在测试集上评测，并与种子提示词对比。

与论文的差异: 未实现 Merge（系统感知合并）；候选只有一个模块（系统提示词）。

依赖: 与 gsm8k_ollama.py 放在同一目录（复用其答案抽取函数）。

冒烟测试:  python gepa_gsm8k.py --smoke
完整运行:  python gepa_gsm8k.py --workers 4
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

# 固定的作答格式要求：自动追加在每个候选提示词之后，不参与进化
FORMAT_SUFFIX = "\n\nEnd your reply with a final line in exactly this format: #### <number>"

REFLECT_TEMPLATE = """I provided an assistant with the following instructions to solve math word problems:
```
{prompt}
```

Below are some problems given to the assistant, together with the assistant's response and feedback on each.

{examples}
Your task is to write an improved version of the instructions for the assistant.
- Read the problems, responses and feedback carefully, and find the reasons for the mistakes.
- Write general guidance that would prevent these kinds of mistakes on new problems. Keep the useful parts of the current instructions.
- Do not copy specific problems or their answers into the instructions.
- Do not mention the final "#### <number>" format line; it is appended automatically.
- Keep the instructions concise.

Provide the new instructions inside a single ``` block."""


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
    """调用 Ollama 原生 /api/chat，关闭思考模式；失败重试 3 次。返回 (文本, done_reason)。"""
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
                resp = json.load(r)
            return resp["message"]["content"], resp.get("done_reason")
        except (OSError, KeyError, json.JSONDecodeError) as e:  # URLError/HTTPError 都是 OSError
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Ollama 请求失败: {last}")


# ---------------------------------------------------------------- rollout 与反馈
def clean_solution(answer):
    """GSM8K 参考解法: 去掉 <<...>> 计算标注与最后的 #### 行。"""
    body = answer.split("####")[0]
    return re.sub(r"<<.*?>>", "", body).strip()


def make_feedback(correct, pred, gold, method, truncated, solution):
    if correct:
        return "Correct."
    parts = [f"The final answer is wrong. The correct answer is {gold}."
             if pred is not None else
             f"No final answer could be extracted. The correct answer is {gold}."]
    if truncated:
        parts.append("The response was cut off at the length limit; reasoning should be more concise.")
    elif method != "hash":
        parts.append("The response did not end with the required '#### <number>' line.")
    parts.append(f"Reference solution:\n{solution}")
    return "\n".join(parts)


def rollout(args, prompt, idx, item):
    gold = to_decimal(item["answer"].split("####")[-1])
    row = {"idx": idx, "question": item["question"], "gold": str(gold)}
    try:
        content, reason = call(args, args.model,
                               [{"role": "system", "content": prompt + FORMAT_SUFFIX},
                                {"role": "user", "content": item["question"]}],
                               0, args.num_predict, args.num_ctx, seed=42)
    except RuntimeError:
        return {**row, "correct": False, "error": True}
    pred, method = extract_answer(content)
    correct = pred is not None and pred == gold
    row.update({"pred": None if pred is None else str(pred), "correct": correct, "error": False,
                "extract": method, "response": content,
                "feedback": make_feedback(correct, pred, gold, method, reason == "length",
                                          clean_solution(item["answer"]))})
    return row


def run_batch(args, prompt, items):
    """items: [(idx, item), ...]；返回按输入顺序排列的行。失败请求按答错计。"""
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda t: rollout(args, prompt, t[0], t[1]), items))
    bad = sum(r["error"] for r in rows)
    if bad:
        print(f"  ⚠ {bad} 次请求失败（按答错计），请检查 Ollama 服务")
    return rows


# ---------------------------------------------------------------- Pareto 选择
def select_candidate(cands, rng):
    """论文 Algorithm 2: 每题取得分最高的候选集合 -> 剔除被支配者 -> 按前沿出现次数加权采样。"""
    n = len(cands[0]["val"])
    front = []
    for i in range(n):
        best = max(c["val"][i] for c in cands)
        front.append({k for k, c in enumerate(cands) if c["val"][i] == best})
    alive = set().union(*front)
    changed = True
    while changed:
        changed = False
        for k in sorted(alive, key=lambda k: sum(cands[k]["val"])):  # 先检查总分低的
            others = alive - {k}
            if all(k not in front[i] or front[i] & others for i in range(n)):
                alive.discard(k)  # 它在每个"最优位"上都有别的候选陪着 -> 被支配
                changed = True
                break
    ks = sorted(alive)
    weights = [sum(1 for i in range(n) if k in front[i]) for k in ks]
    return rng.choices(ks, weights=weights)[0]


# ---------------------------------------------------------------- 反思
def shorten(text, limit=1500):
    return text if len(text) <= limit else text[:900] + "\n...[省略]...\n" + text[-500:]


def reflect(args, parent_prompt, rows):
    examples = []
    for n, r in enumerate((r for r in rows if not r["error"]), 1):
        examples.append(f"# Problem {n}\n{r['question']}\n\n## Assistant's response\n"
                        f"{shorten(r['response'])}\n\n## Feedback\n{r['feedback']}\n")
    if not examples:
        return None
    prompt = REFLECT_TEMPLATE.format(prompt=parent_prompt, examples="\n".join(examples))
    text, _ = call(args, args.reflection_model or args.model,
                   [{"role": "user", "content": prompt}],
                   args.reflect_temperature, 1024, args.reflect_ctx)
    m = re.findall(r"```[a-zA-Z]*\n?(.*?)```", text, re.S)
    if m:
        cand = m[0]
    elif "```" in text:  # 结尾被截断
        cand = text.split("```", 1)[1].split("\n", 1)[-1]
    else:
        cand = text
    cand = cand.strip()
    return cand if 10 <= len(cand) <= 3000 else None


# ---------------------------------------------------------------- 主流程
def mean(xs):
    return sum(xs) / len(xs)


def main():
    p = argparse.ArgumentParser(description="GEPA x GSM8K x Ollama")
    p.add_argument("--model", default="qwen3.5:4b", help="任务模型（作答、被优化提示词的模型）")
    p.add_argument("--reflection-model", help="反思模型，默认与 --model 相同")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--train-data", default="data/gsm8k_train.jsonl")
    p.add_argument("--test-data", default="data/gsm8k_test.jsonl")
    p.add_argument("--seed-prompt", default="Solve the math problem.")
    p.add_argument("--budget", type=int, default=800,
                   help="rollout 预算（含种子评估、小批量、Pareto 评估）；每轮开始前检查，最后一轮可能略超")
    p.add_argument("--train-size", type=int, default=100, help="D_feedback 大小")
    p.add_argument("--val-size", type=int, default=40, help="D_pareto 大小")
    p.add_argument("--minibatch", type=int, default=3, help="每轮反思用的小批量大小（论文 3）")
    p.add_argument("--reflect-temperature", type=float, default=0.8)
    p.add_argument("--reflect-ctx", type=int, default=8192)
    p.add_argument("--test-limit", type=int, help="只测前 N 条测试集")
    p.add_argument("--skip-seed-baseline", action="store_true", help="最终评测只测最优候选")
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-predict", type=int, default=1024)
    p.add_argument("--workers", type=int, default=1, help="并发数，需配合服务端 OLLAMA_NUM_PARALLEL")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="results_gepa")
    p.add_argument("--fresh", action="store_true", help="忽略已有状态，重新开始")
    p.add_argument("--smoke", action="store_true",
                   help="冒烟预设: 预算 60，反馈集 12，Pareto 集 8，小批量 2，测试 10 条")
    args = p.parse_args()
    if args.smoke:
        args.budget, args.train_size, args.val_size, args.minibatch, args.test_limit = 60, 12, 8, 2, 10
        args.outdir = args.outdir.rstrip("/") + "_smoke"

    train_all = load_jsonl(args.train_data, "train")
    test = load_jsonl(args.test_data, "test")
    if args.test_limit:
        test = test[:args.test_limit]
    pool = random.Random(args.seed).sample(train_all, min(args.val_size + args.train_size, len(train_all)))
    pareto = list(enumerate(pool[:args.val_size]))
    feedback = list(enumerate(pool[args.val_size:]))
    if not feedback or not pareto:
        sys.exit("训练数据不足以拆分出反馈集和 Pareto 集，请调小 --train-size / --val-size。")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    state_path = outdir / "gepa_state.json"
    config = {"model": args.model, "reflection_model": args.reflection_model or args.model,
              "train_size": len(feedback), "val_size": len(pareto), "minibatch": args.minibatch,
              "seed": args.seed, "seed_prompt": args.seed_prompt}
    state = {"config": config, "candidates": [], "budget_used": 0, "iteration": 0, "log": [], "test": {}}
    if state_path.exists() and not args.fresh:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["config"] != config:
            sys.exit("已有状态的配置与当前参数不一致，请加 --fresh 或换 --outdir。")
        print(f"从断点续跑: 已迭代 {state['iteration']} 轮，候选 {len(state['candidates'])} 个，"
              f"已用预算 {state['budget_used']}")

    def save():
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    cands = state["candidates"]
    t0 = time.time()

    # 种子提示词在 D_pareto 上评估
    if not cands:
        print(f"[init] 在 D_pareto（{len(pareto)} 题）评估种子提示词")
        rows = run_batch(args, args.seed_prompt, pareto)
        cands.append({"prompt": args.seed_prompt, "parent": None, "iter": 0,
                      "val": [int(r["correct"]) for r in rows]})
        state["budget_used"] += len(pareto)
        print(f"  Pareto 平均分 {mean(cands[0]['val']):.3f}")
        save()

    # 进化循环
    while state["budget_used"] + 2 * args.minibatch <= args.budget:
        it = state["iteration"] + 1
        rng = random.Random(args.seed * 10007 + it)
        k = select_candidate(cands, rng)
        batch = rng.sample(feedback, min(args.minibatch, len(feedback)))
        parent_rows = run_batch(args, cands[k]["prompt"], batch)
        state["budget_used"] += len(batch)
        ps = sum(r["correct"] for r in parent_rows)
        entry = {"iter": it, "parent": k, "parent_minibatch": ps, "size": len(batch)}

        if ps == len(batch):
            entry["outcome"] = "skip_perfect"  # 全对没有可反思的素材
        else:
            try:
                new_prompt = reflect(args, cands[k]["prompt"], parent_rows)
            except RuntimeError as e:
                new_prompt = None
                print(f"  ⚠ 反思请求失败: {e}")
            if not new_prompt:
                entry["outcome"] = "reflect_failed"
            elif any(c["prompt"] == new_prompt for c in cands):
                entry["outcome"] = "duplicate"
            else:
                child_rows = run_batch(args, new_prompt, batch)
                state["budget_used"] += len(batch)
                cs = sum(r["correct"] for r in child_rows)
                entry["child_minibatch"] = cs
                if cs > ps:  # 小批量上严格提升才接受，并做完整 Pareto 评估
                    val_rows = run_batch(args, new_prompt, pareto)
                    state["budget_used"] += len(pareto)
                    cands.append({"prompt": new_prompt, "parent": k, "iter": it,
                                  "val": [int(r["correct"]) for r in val_rows]})
                    entry["outcome"] = "accepted"
                    entry["new_id"] = len(cands) - 1
                    entry["val_mean"] = round(mean(cands[-1]["val"]), 3)
                else:
                    entry["outcome"] = "rejected"

        state["iteration"] = it
        state["log"].append(entry)
        best_mean = max(mean(c["val"]) for c in cands)
        print(f"[iter {it}] 父代#{k} 小批量 {ps}/{len(batch)}"
              + (f" -> 子代 {entry['child_minibatch']}/{len(batch)}" if "child_minibatch" in entry else "")
              + f"  {entry['outcome']}"
              + (f" (Pareto {entry['val_mean']})" if "val_mean" in entry else "")
              + f"  | 池 {len(cands)}  最优 {best_mean:.3f}  预算 {state['budget_used']}/{args.budget}"
              + f"  {time.time() - t0:.0f}s")
        save()

    # 选最优: Pareto 平均分最高，并列取更短者
    best_id = max(range(len(cands)), key=lambda i: (mean(cands[i]["val"]), -len(cands[i]["prompt"])))
    best = cands[best_id]
    print(f"\n===== 最优候选 #{best_id}（Pareto 平均 {mean(best['val']):.3f}）=====\n{best['prompt']}\n")

    # 测试集评测
    to_eval = [("gepa_best", best["prompt"])]
    if not args.skip_seed_baseline and best_id != 0:
        to_eval.append(("seed", args.seed_prompt))
    test_items = list(enumerate(test))
    for name, prompt in to_eval:
        if state["test"].get(name, {}).get("total") == len(test) \
                and state["test"][name].get("prompt") == prompt:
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

    summary = {"config": config, "args": vars(args), "best_id": best_id,
               "best_prompt": best["prompt"], "best_val_mean": round(mean(best["val"]), 4),
               "pool_size": len(cands), "iterations": state["iteration"],
               "budget_used": state["budget_used"],
               "accepted": sum(e["outcome"] == "accepted" for e in state["log"]),
               "test": state["test"], "wall_time_this_run_s": round(time.time() - t0, 1)}
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print("\n===== 测试集结果 =====")
    for name, v in state["test"].items():
        print(f"{v['accuracy']:5.1f}%  {name}")
    print(f"候选池 {len(cands)} 个，接受 {summary['accepted']} / {state['iteration']} 轮，"
          f"结果见 {outdir}/")


if __name__ == "__main__":
    main()
