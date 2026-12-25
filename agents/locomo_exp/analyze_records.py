from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
from tqdm import tqdm
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI

JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator for multi-session QA. Evaluate whether the model's prediction (Pred) "
    "is semantically equivalent to or correctly answers the question based on the gold reference (Gold). "
    "If the gold reference is empty or indicates uncertainty/unanswerability, and the prediction properly "
    "abstains or states uncertainty, score it 1.0; "
    "if the prediction contains clearly outdated/contradictory facts or hallucinations, score it 0.0; "
    "score partially correct answers as 0.5. "
    'Output ONLY valid JSON: {"score": 0.0 | 0.5 | 1.0, "reason": "brief justification under 30 words"}'
)


class JudgeClient:
    def __init__(
        self,
        model: str,
        cache_dir: str | Path = "cache/llm_judge",
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY", "ollama"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
            timeout=120.0,
        )

    def _cache_path(self, payload: dict[str, Any]) -> Path:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    @staticmethod
    def _parse_judge_output(text: str) -> tuple[float, str]:
        cleaned = text.strip()
        # 兼容 ```json ... ``` 包裹
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                score = float(obj.get("score", 0.0))
                score = max(0.0, min(1.0, score))
                reason = str(obj.get("reason", "")).strip()
                return score, reason
            except (ValueError, TypeError):
                pass
        # 兜底数字提取
        num_match = re.search(r"\b(1\.0|0\.5|0\.0|1|0)\b", cleaned)
        score = float(num_match.group(1)) if num_match else 0.0
        return score, cleaned[:120]

    def score(self, question: str, gold: str, pred: str, category: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "category": category,
            "question": question,
            "gold": gold,
            "pred": pred,
        }
        cache_path = self._cache_path(payload)
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        user_msg = (
            f"题型：{category}\n"
            f"问题：{question}\n"
            f"标准答案：{gold}\n"
            f"模型预测：{pred}"
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw_content = (resp.choices[0].message.content or "").strip()
        score, reason = self._parse_judge_output(raw_content)
        result = {"judge_score": score, "judge_reason": reason}
        cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result


def load_records(pattern: str) -> list[dict[str, Any]]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"未匹配到任何记录文件: {pattern}")
    records: list[dict[str, Any]] = []
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row.setdefault("_source_file", p)
                row.setdefault("_line_no", line_no)
                records.append(row)
    return records


def heuristic_error_bucket(row: dict[str, Any]) -> str:
    pred = str(row.get("pred_answer", "")).strip().lower()
    gold = str(row.get("gold_answer", "")).strip().lower()
    f1 = float(row.get("f1", 0.0))
    judge = float(row.get("judge_score", f1))

    refusal_markers = ("不确定", "无法确认", "未提及", "没有提到", "not mentioned", "unknown", "cannot verify")
    if not pred or any(k in pred for k in refusal_markers):
        if any(k in gold for k in refusal_markers):
            return "refusal_mismatch_gold"
        return "under_retrieval_or_refusal"
    if judge == 0.0 and f1 < 0.15:
        return "wrong_fact_or_stale_memory"
    if f1 < 0.5:
        return "partial_or_off_granularity"
    return "judge_disagreement_with_f1"


def compute_pareto_flags(rows: list[dict[str, Any]], cost_key: str, qual_key: str) -> set[int]:
    """
    返回帕累托前沿行索引：在成本（cost_key）更低或相等时，质量（qual_key）没有严格更高的点。
    """
    indexed = sorted(enumerate(rows), key=lambda x: (x[1][cost_key], -x[1][qual_key]))
    best_qual = -1.0
    pareto_idx: set[int] = set()
    for idx, r in indexed:
        q = r[qual_key]
        if q > best_qual + 1e-9:
            pareto_idx.add(idx)
            best_qual = q
    return pareto_idx


def build_pareto_table(records: list[dict[str, Any]], use_judge: bool) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(str(r.get("method", "unknown")), str(r.get("category", "unknown")))].append(r)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (method, cat), items in groups.items():
        n = len(items)
        avg_f1 = sum(float(x.get("f1", 0.0)) for x in items) / n
        has_judge = any("judge_score" in x and x["judge_score"] is not None for x in items)
        avg_judge = (
            sum(float(x.get("judge_score", 0.0)) for x in items) / n
            if (use_judge and has_judge)
            else avg_f1
        )
        avg_ret_tok = sum(float(x.get("retrieved_tokens", 0.0)) for x in items) / n
        avg_prompt_tok = sum(float(x.get("prompt_tokens", 0.0)) for x in items) / n
        cost_for_pareto = avg_ret_tok if avg_ret_tok > 0 else avg_prompt_tok
        qual_metric = avg_judge if (use_judge and has_judge) else avg_f1
        efficiency = qual_metric / max(1.0, cost_for_pareto / 1000.0)

        entry = {
            "method": method,
            "category": cat,
            "n": n,
            "avg_f1": round(avg_f1, 4),
            "avg_judge": round(avg_judge, 4) if (use_judge and has_judge) else None,
            "avg_retrieved_tokens": round(avg_ret_tok, 1),
            "avg_prompt_tokens": round(avg_prompt_tok, 1),
            "qual_per_1k_ret_tokens": round(efficiency, 4),
            "pareto_optimal": False,
        }
        by_cat[cat].append(entry)

    final_rows: list[dict[str, Any]] = []
    for cat, entries in sorted(by_cat.items()):
        qual_key = "avg_judge" if entries[0]["avg_judge"] is not None else "avg_f1"
        cost_key = "avg_retrieved_tokens" if any(e["avg_retrieved_tokens"] > 0 for e in entries) else "avg_prompt_tokens"
        pareto_idx = compute_pareto_flags(entries, cost_key=cost_key, qual_key=qual_key)
        for i, e in enumerate(entries):
            e["pareto_optimal"] = i in pareto_idx
            final_rows.append(e)

    final_rows.sort(key=lambda x: (x["category"], x["avg_retrieved_tokens"], -x["avg_f1"]))
    return final_rows


def export_error_samples(
    records: list[dict[str, Any]],
    out_jsonl: Path,
    out_md: Path,
    per_group: int = 5,
    threshold: float = 0.5,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in records:
        f1 = float(r.get("f1", 0.0))
        judge = r.get("judge_score")
        score = float(judge) if judge is not None else f1
        if score < threshold or f1 < threshold:
            enriched = dict(r)
            enriched["error_bucket"] = heuristic_error_bucket(enriched)
            buckets[(str(r.get("method", "unknown")), str(r.get("category", "unknown")))].append(enriched)

    sampled: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        k = min(per_group, len(items))
        chosen = rng.sample(items, k=k)
        for c in chosen:
            c["sample_group"] = f"{key[0]}::{key[1]}"
        sampled.extend(chosen)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in sampled:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 汇总错题桶分布
    bucket_counts: dict[str, int] = defaultdict(int)
    for row in sampled:
        bucket_counts[row["error_bucket"]] += 1

    lines = [
        "# 错题抽样复核报告",
        "",
        f"- 抽样总数：{len(sampled)}（每 `(method, category)` 最多 {per_group} 条，阈值 `< {threshold}`）",
        "- 启发式归因分布：" + (", ".join(f"{k}={v}" for k, v in sorted(bucket_counts.items())) or "无"),
        "",
    ]
    for row in sampled:
        lines.extend(
            [
                f"## [{row.get('method')}] {row.get('category')} | `{row.get('qid')}` | `{row.get('error_bucket')}`",
                f"- **F1 / Judge**: {row.get('f1')} / {row.get('judge_score', 'N/A')}",
                f"- **问题**: {row.get('question')}",
                f"- **标准答案**: {row.get('gold_answer')}",
                f"- **模型预测**: {row.get('pred_answer')}",
                f"- **Judge 理由**: {row.get('judge_reason', '')}",
                "",
            ]
        )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def render_pareto_markdown(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Category",
        "Method",
        "N",
        "Avg F1",
        "Avg Judge",
        "Avg Ret Tok",
        "Avg Prompt Tok",
        "Qual/1k Ret",
        "Pareto",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        judge_str = "N/A" if r["avg_judge"] is None else f"{r['avg_judge']:.4f}"
        pareto_str = "YES" if r["pareto_optimal"] else "no"
        lines.append(
            f"| {r['category']} | {r['method']} | {r['n']} | {r['avg_f1']:.4f} | "
            f"{judge_str} | {r['avg_retrieved_tokens']:.1f} | {r['avg_prompt_tokens']:.1f} | "
            f"{r['qual_per_1k_ret_tokens']:.4f} | {pareto_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/records_*.jsonl", help="记录文件 glob 模式")
    parser.add_argument("--out-dir", default="outputs/analysis", help="分析产物输出目录")
    parser.add_argument("--judge-model", default="", help="留空则跳过 LLM Judge，仅做帕累托与错题导出")
    parser.add_argument("--judge-cache", default="caches/llm_judge")
    parser.add_argument("--error-threshold", type=float, default=0.5)
    parser.add_argument("--per-group", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_records(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_judge = bool(args.judge_model.strip())
    if use_judge:
        judge = JudgeClient(model=args.judge_model.strip(), cache_dir=args.judge_cache)
        for r in tqdm(records, desc="Judging records", unit="rec"):
            res = judge.score(
                question=str(r.get("question", "")),
                gold=str(r.get("gold_answer", "")),
                pred=str(r.get("pred_answer", "")),
                category=str(r.get("category", "unknown")),
            )
            r["judge_score"] = res["judge_score"]
            r["judge_reason"] = res["judge_reason"]

        judged_path = out_dir / "records_judged.jsonl"
        with judged_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pareto_rows = build_pareto_table(records, use_judge=use_judge)
    (out_dir / "pareto_by_category.json").write_text(
        json.dumps(pareto_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pareto_md = render_pareto_markdown(pareto_rows)
    (out_dir / "pareto_by_category.md").write_text(pareto_md, encoding="utf-8")
    print(pareto_md)

    export_error_samples(
        records=records,
        out_jsonl=out_dir / "error_samples.jsonl",
        out_md=out_dir / "error_samples.md",
        per_group=args.per_group,
        threshold=args.error_threshold,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
