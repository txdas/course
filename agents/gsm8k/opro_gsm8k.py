#!/usr/bin/env python3
"""OPRO (Yang et al., 2023, Google DeepMind, "Large Language Models as Optimizers")
在 GSM8K 上的提示词优化与评测，使用 Ollama 本地模型。

流程:
  1. 在 GSM8K 训练集的固定子集上给每条"指令"打分（准确率 0-100）。
  2. 把历史指令及得分（升序，取 top-k）+ 几道示例题放进 meta-prompt，
     让优化器 LLM（temperature=1.0）生成新指令。
  3. 对新指令打分，加入历史，重复若干步。
  4. 在 GSM8K 测试集上评测最优指令，并与"无指令"和 "Let's think step by step." 对比。

依赖: 与 gsm8k_ollama.py 放在同一目录（复用其答案抽取函数），仅用标准库。

冒烟测试:  python opro_gsm8k.py --smoke
完整运行:  python opro_gsm8k.py --workers 4
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from gsm8k_ollama import extract_answer, to_decimal

BASE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"

# 固定的作答格式要求（不参与优化），保证答案可被稳定抽取
SCORER_SYSTEM = "Solve the math problem. End your reply with a final line in exactly this format: #### <number>"

INIT_INSTRUCTIONS = ["Let's solve the problem."]  # 论文中 GSM8K 的初始指令
BASELINES = ["", "Let's think step by step."]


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


def call(args, model, messages, temperature, num_predict, seed=None):
    """调用 Ollama 原生 /api/chat，关闭思考模式；失败重试 3 次。"""
    options = {"temperature": temperature, "num_ctx": args.num_ctx, "num_predict": num_predict}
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


def build_user(instruction, question, position):
    if not instruction:
        return question
    return f"{instruction}\n\n{question}" if position == "q_begin" else f"{question}\n\n{instruction}"


# ---------------------------------------------------------------- 打分
def solve_one(args, instruction, idx, item):
    content = call(args, args.model,
                   [{"role": "system", "content": SCORER_SYSTEM},
                    {"role": "user", "content": build_user(instruction, item["question"], args.position)}],
                   temperature=0, num_predict=args.num_predict, seed=42)
    pred, method = extract_answer(content)
    gold = to_decimal(item["answer"].split("####")[-1])
    return {"idx": idx, "gold": str(gold), "pred": None if pred is None else str(pred),
            "correct": pred is not None and pred == gold, "extract": method, "response": content}


def score_many(args, instructions, items):
    """所有 (指令, 题目) 对共用一个线程池。返回 {指令: 行列表}；请求失败的题按答错计。"""
    rows = {ins: [] for ins in instructions}
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(solve_one, args, ins, i, it): ins
                for ins in instructions for i, it in enumerate(items)}
        for f in as_completed(futs):
            try:
                rows[futs[f]].append(f.result())
            except RuntimeError:
                errors += 1
    if errors:
        print(f"  ⚠ {errors} 次请求失败（按答错计），请检查 Ollama 服务")
    return rows


def accuracy(rows, n):
    return round(100 * sum(r["correct"] for r in rows) / n, 1)


# ---------------------------------------------------------------- 优化器
def meta_prompt(history, exemplars, top_k, position):
    shown = sorted(history.items(), key=lambda kv: kv[1])[-top_k:]  # 升序，最好的排在最后
    parts = ["Your task is to generate the instruction <INS>. Below are some previous "
             "instructions with their scores. The score ranges from 0 to 100.\n"]
    for ins, sc in shown:
        parts.append(f"text:\n{ins}\nscore:\n{sc:g}\n")
    parts.append("Below are some problems.\n")
    for item in exemplars:
        q = item["question"]
        qa = f"Q: <INS>\n{q}\nA:" if position == "q_begin" else f"Q: {q}\n<INS>\nA:"
        gold = item["answer"].split("####")[-1].strip()
        parts.append(f"Problem:\n{qa}\nGround truth answer:\n{gold}\n")
    parts.append("Generate an instruction that is different from all the instructions <INS> "
                 "above, and has a higher score than all the instructions <INS> above. The "
                 "instruction should begin with <INS> and end with </INS>. The instruction "
                 "should be concise, effective, and generally applicable to all problems above.")
    return "\n".join(parts)


def parse_instruction(text):
    m = re.findall(r"<INS>(.*?)</INS>", text, re.S)
    if m:
        ins = m[0]
    elif "<INS>" in text:
        ins = text.split("<INS>", 1)[1]
    else:
        return None
    ins = re.sub(r"\s+", " ", ins).strip()
    return ins if 0 < len(ins) <= 300 else None


def propose(args, history, train, step):
    rng = random.Random(args.seed * 7919 + step)
    exemplars = rng.sample(train, args.num_exemplars)
    prompt = meta_prompt(history, exemplars, args.top_k, args.position)
    opt_model = args.optimizer_model or args.model
    cands = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(call, args, opt_model, [{"role": "user", "content": prompt}],
                            args.opt_temperature, 512, args.seed * 1000 + step * 100 + j)
                for j in range(args.candidates)]
        for f in futs:
            try:
                ins = parse_instruction(f.result())
            except RuntimeError as e:
                print(f"  ⚠ 优化器请求失败: {e}")
                continue
            if ins and ins not in history and ins not in cands:
                cands.append(ins)
    return cands


# ---------------------------------------------------------------- 主流程
def main():
    p = argparse.ArgumentParser(description="OPRO x GSM8K x Ollama")
    p.add_argument("--model", default="qwen3.5:4b", help="打分模型（被优化提示词的模型）")
    p.add_argument("--optimizer-model", help="优化器模型，默认与 --model 相同")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--train-data", default="data/gsm8k_train.jsonl")
    p.add_argument("--test-data", default="data/gsm8k_test.jsonl")
    p.add_argument("--position", choices=["q_begin", "q_end"], default="q_begin",
                   help="指令放在题目之前或之后")
    p.add_argument("--steps", type=int, default=20, help="优化步数（论文约 200）")
    p.add_argument("--candidates", type=int, default=8, help="每步生成的候选指令数（论文 8）")
    p.add_argument("--train-size", type=int, default=100, help="训练打分子集大小（论文约 261）")
    p.add_argument("--top-k", type=int, default=20, help="meta-prompt 保留的历史指令数")
    p.add_argument("--num-exemplars", type=int, default=3, help="meta-prompt 中的示例题数")
    p.add_argument("--opt-temperature", type=float, default=1.0)
    p.add_argument("--test-limit", type=int, help="只测前 N 条测试集")
    p.add_argument("--skip-baselines", action="store_true", help="最终评测只测最优指令")
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-predict", type=int, default=1024)
    p.add_argument("--workers", type=int, default=1, help="并发数，需配合服务端 OLLAMA_NUM_PARALLEL")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="results_opro")
    p.add_argument("--fresh", action="store_true", help="忽略已有状态，重新开始")
    p.add_argument("--smoke", action="store_true", help="冒烟预设: 2 步 × 3 候选，训练 10 条，测试 10 条")
    args = p.parse_args()
    if args.smoke:
        args.steps, args.candidates, args.train_size, args.test_limit = 2, 3, 10, 10
        args.outdir = args.outdir.rstrip("/") + "_smoke"

    train_all = load_jsonl(args.train_data, "train")
    test = load_jsonl(args.test_data, "test")
    if args.test_limit:
        test = test[:args.test_limit]
    train_sub = random.Random(args.seed).sample(train_all, min(args.train_size, len(train_all)))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    state_path = outdir / "opro_state.json"
    config = {"model": args.model, "optimizer_model": args.optimizer_model or args.model,
              "position": args.position, "train_size": len(train_sub), "seed": args.seed}
    state = {"config": config, "history": [], "steps_done": 0, "test": {}}
    if state_path.exists() and not args.fresh:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["config"] != config:
            sys.exit("已有状态的配置与当前参数不一致（模型/位置/训练集大小/seed），请加 --fresh 或换 --outdir。")
        print(f"从断点续跑: 已完成 {state['steps_done']} 步，历史指令 {len(state['history'])} 条")

    def save():
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    history = {h["instruction"]: h["score"] for h in state["history"]}
    n = len(train_sub)
    t0 = time.time()

    # step 0: 初始指令打分
    if state["steps_done"] == 0 and not history:
        print(f"[step 0] 评估初始指令（训练子集 {n} 题）")
        for ins, rows in score_many(args, INIT_INSTRUCTIONS, train_sub).items():
            sc = accuracy(rows, n)
            history[ins] = sc
            state["history"].append({"step": 0, "instruction": ins, "score": sc})
            print(f"  {sc:5.1f}  {ins}")
        save()

    # 优化循环
    for step in range(state["steps_done"] + 1, args.steps + 1):
        cands = propose(args, history, train_all, step)
        print(f"[step {step}/{args.steps}] 新候选 {len(cands)} 条")
        if cands:
            for ins, rows in score_many(args, cands, train_sub).items():
                sc = accuracy(rows, n)
                history[ins] = sc
                state["history"].append({"step": step, "instruction": ins, "score": sc})
                print(f"  {sc:5.1f}  {ins}")
        best_ins, best_sc = max(history.items(), key=lambda kv: kv[1])
        print(f"  当前最优 {best_sc:.1f}: {best_ins}   (累计 {time.time() - t0:.0f}s)")
        state["steps_done"] = step
        save()

    # 选最优: 分数相同取更短者
    best_ins, best_sc = max(history.items(), key=lambda kv: (kv[1], -len(kv[0])))
    print(f"\n===== 最优指令（训练子集 {best_sc:.1f}）=====\n{best_ins}\n")

    # 测试集评测
    to_eval = [best_ins] + ([] if args.skip_baselines else [b for b in BASELINES if b != best_ins])
    for k, ins in enumerate(to_eval):
        key = ins if ins else "<无指令>"
        if state["test"].get(key, {}).get("total") == len(test):
            continue
        print(f"在测试集（{len(test)} 题）评测: {key}")
        rows = score_many(args, [ins], test)[ins]
        rows.sort(key=lambda r: r["idx"])
        acc = accuracy(rows, len(test))
        state["test"][key] = {"accuracy": acc, "correct": sum(r["correct"] for r in rows),
                              "answered": len(rows), "total": len(test),
                              "fallback_extract": sum(r["extract"] != "hash" for r in rows)}
        (outdir / f"test_{k}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        save()
        print(f"  准确率 {acc:.1f}%")

    summary = {"config": config, "args": vars(args), "best_instruction": best_ins,
               "best_train_score": best_sc, "test": state["test"],
               "wall_time_this_run_s": round(time.time() - t0, 1)}
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print("\n===== 测试集结果 =====")
    for key, v in state["test"].items():
        tag = "  <- OPRO 最优" if key == best_ins else ""
        print(f"{v['accuracy']:5.1f}%  {key}{tag}")


if __name__ == "__main__":
    main()
