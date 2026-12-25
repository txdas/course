"""记忆树的检索消融（不调用答题 LLM）：按证据召回率和 token 数比较。

用法：
    python eval_tree_recall.py --data locomo10.json                      # 不生成摘要，只看结构的作用
    python eval_tree_recall.py --data locomo10.json --model gemma4:e2b   # 建库时生成摘要

每行是一种查询期配置；tokens 是返回上下文的平均估计 token 数。
记忆树按 token 预算取 episode，扁平基线取固定的 k 个 chunk，比较时请同时看 tokens 列。
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from hier_store import HierTimeStore
from loaders import load_locomo, split_dev_test
from retrieval import OllamaEmbedder
from stores import HybridRAGStore, estimate_context_tokens, evidence_ids

# (名称, 查询期参数)。horizon=0 且 session_weight=0 即"只按 episode 局部相关度排序"
CONFIGS = [
    ("tree:flat-episodes", dict(horizon=0, session_weight=0.0, use_temporal=False, use_timeline=False)),
    ("tree:+session", dict(horizon=0, session_weight=0.5, use_temporal=False, use_timeline=False)),
    ("tree:+propagation", dict(horizon=2, session_weight=0.5, use_temporal=False, use_timeline=False)),
    ("tree:+temporal", dict(horizon=2, session_weight=0.5, use_temporal=True, use_timeline=False)),
    ("tree:+timeline", dict(horizon=2, session_weight=0.5, use_temporal=True, use_timeline=True)),
]


def _recall(text: str, want: list[str]) -> float:
    return sum(bool(re.search(re.escape(e) + r"(?!\d)", text)) for e in want) / len(want)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-size", type=int, default=2)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--model", default=None, help="给了才在建库时生成摘要")
    ap.add_argument("--segmentation", default="semantic", choices=["semantic", "fixed"])
    ap.add_argument("--top-k", type=int, default=5, help="树最多取的 episode 数 / 基线取的 chunk 数")
    ap.add_argument("--budget", type=int, default=2500, help="记忆树的 token 预算")
    ap.add_argument("--out", default="outputs/tree_recall.csv")
    args = ap.parse_args()

    convs, qas = load_locomo(args.data)
    dev_qas, _ = split_dev_test(sorted(convs), qas, args.dev_size)
    eval_qas = [q for q in dev_qas if q.category != "adversarial" and evidence_ids(q.evidence)]
    cats = sorted({q.category for q in eval_qas})
    print(f"评估题数 {len(eval_qas)}（第5类和无证据标注的题已排除）；类别 {cats}")

    embedder = OllamaEmbedder(args.embed_model)
    stores_dir = Path(args.cache_dir) / "stores"
    llm = None
    if args.model:
        from llm_client import CachedOllamaClient
        llm = CachedOllamaClient(model=args.model, cache_dir=Path(args.cache_dir) / "llm_tree",
                                 temperature=0.0, num_ctx=8192, num_predict=320)
    tree = HierTimeStore(stores_dir, embedder=embedder, llm=llm, segmentation=args.segmentation,
                         token_budget=args.budget)
    flat = HybridRAGStore(stores_dir, chunk_size=4, embedder=embedder)

    rec: dict[tuple[str, str], list[float]] = defaultdict(list)
    tok: dict[str, list[int]] = defaultdict(list)
    names = [c[0] for c in CONFIGS] + ["flat:hybrid-chunk4"]

    for cid in sorted({q.conv_id for q in eval_qas}):
        tree.build_or_load(cid, convs[cid])
        flat.build_or_load(cid, convs[cid])
        for q in (x for x in eval_qas if x.conv_id == cid):
            want = evidence_ids(q.evidence)
            for name, params in CONFIGS:
                for k, v in params.items():
                    setattr(tree, k, v)
                items = tree.retrieve(q.question, top_k=args.top_k)
                rec[(name, q.category)].append(_recall("\n".join(items), want))
                tok[name].append(estimate_context_tokens(items))
            items = flat.retrieve(q.question, top_k=args.top_k)
            rec[("flat:hybrid-chunk4", q.category)].append(_recall("\n".join(items), want))
            tok["flat:hybrid-chunk4"].append(estimate_context_tokens(items))

    print(f"\n{'config':<22}{'tokens':>8}{'macro':>8}  " + "  ".join(f"{c[:11]:>11}" for c in cats))
    rows = []
    for name in names:
        per = [float(np.mean(rec[(name, c)])) if rec[(name, c)] else float("nan") for c in cats]
        macro, avg_tok = float(np.nanmean(per)), float(np.mean(tok[name]))
        print(f"{name:<22}{avg_tok:>8.0f}{macro:>8.3f}  " + "  ".join(f"{p:>11.3f}" for p in per))
        rows.append([name, round(avg_tok), round(macro, 4)] + [round(p, 4) for p in per])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "avg_tokens", "macro_recall"] + [f"recall_{c}" for c in cats])
        w.writerows(rows)
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
