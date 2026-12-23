import argparse
import json
import re
from pathlib import Path
from openai import OpenAI

JUDGE_TEMPLATE = """Judge whether the following [response] to [question] is correct based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put 'None' if there is no exact final answer.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on whether there are meaningful differences. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer].

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""


def load_ground_truth(path):
    gt = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # 字段名为我凭记忆写的，请对照真值文件的第一行核对
            gt[str(r["query_id"])] = {
                "question": r["query"],
                "answer": r["answer"],
                "gold_docids": {str(d["docid"]) if isinstance(d, dict) else str(d)
                                for d in r.get("gold_docs", [])},
            }
    return gt


def response_text(rec):
    # 取最后一段 output_text；你的 run 文件格式不同的话改这里
    parts = [x.get("output", "") for x in rec.get("result", []) if x.get("type") == "output_text"]
    return parts[-1] if parts else ""


def judge(client, model, question, response, answer):
    prompt = JUDGE_TEMPLATE.format(question=question, response=response, correct_answer=answer)
    out = client.chat.completions.create(
        model=model, temperature=0, messages=[{"role": "user", "content": prompt}]
    ).choices[0].message.content or ""
    m = re.search(r"correct:\s*(yes|no)", out, re.I)
    return (m.group(1).lower() == "yes") if m else False, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--ground_truth", default="data/browsecomp_plus_decrypted.jsonl")
    ap.add_argument("--judge_model", default="qwen3:32b")
    ap.add_argument("--judge_url", default="http://localhost:11434/v1")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    gt = load_ground_truth(args.ground_truth)
    client = OpenAI(base_url=args.judge_url, api_key="ollama")
    in_dir = Path(args.input_dir)

    rows = []
    for fp in sorted(in_dir.glob("*.json")):
        if fp.name in ("summary.json", "evaluation.json"):
            continue
        rec = json.loads(fp.read_text(encoding="utf-8"))
        qid = str(rec["query_id"])
        if qid not in gt:
            continue
        g = gt[qid]
        resp = response_text(rec)
        ok, raw = judge(client, args.judge_model, g["question"], resp, g["answer"]) if resp else (False, "")
        retrieved = set(map(str, rec.get("retrieved_docids", [])))
        recall = len(retrieved & g["gold_docids"]) / len(g["gold_docids"]) if g["gold_docids"] else None
        rows.append({"query_id": qid, "correct": ok, "recall": recall,
                     "search_calls": rec.get("tool_call_counts", {}).get("search", 0),
                     "status": rec.get("status"), "judge_output": raw})
        print(f"{qid}: {'✓' if ok else '✗'}  recall={recall}  searches={rows[-1]['search_calls']}")

    n = len(rows)
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    summary = {
        "n_evaluated": n,
        "accuracy": sum(r["correct"] for r in rows) / n if n else 0,
        "recall": sum(recalls) / len(recalls) if recalls else None,
        "avg_search_calls": sum(r["search_calls"] for r in rows) / n if n else 0,
        "judge_model": args.judge_model,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out = Path(args.output) if args.output else in_dir / "evaluation.json"
    out.write_text(json.dumps({"summary": summary, "per_query": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
