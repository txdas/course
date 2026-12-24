"""只评估检索（不调用答题 LLM）：按证据召回率比较 BM25 / 向量 / 混合 / 混合+重排。

用法：
    python eval_retrieval.py --data locomo10.json
    python eval_retrieval.py --data locomo10.json --no-rerank --chunk-sizes 2,4

比较不同 chunk_size 时请以 tokens 列对齐，不要只看 k：
chunk 越大，同样的 k 覆盖的对话越多，召回率天然更高。
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from loaders import load_locomo, split_dev_test
from retrieval import CrossEncoderReranker, OllamaEmbedder
from stores import HybridRAGStore, estimate_context_tokens, evidence_ids

_ID_RE = re.compile(r"^\[(D\d+:\d+) \|", re.M)   # 每个 chunk 内每行以 "[D1:3 | ..." 开头


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-size", type=int, default=2)
    ap.add_argument("--cache-dir", default="caches")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--chunk-sizes", default="1,2")
    ap.add_argument("--ks", default="3,5,10,20", help="k 超过 --pool 的部分没有意义")
    ap.add_argument("--pool", type=int, default=30, help="每路召回及重排的候选数")
    ap.add_argument("--out", default="outputs/retrieval_eval.csv")
    args = ap.parse_args()

    chunk_sizes = [int(x) for x in args.chunk_sizes.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    convs, qas = load_locomo(args.data)
    dev_qas, _ = split_dev_test(sorted(convs), qas, args.dev_size)
    eval_qas = [q for q in dev_qas if q.category != "adversarial" and evidence_ids(q.evidence)]
    cats = sorted({q.category for q in eval_qas})
    print(f"评估题数 {len(eval_qas)}（第5类和无证据标注的题已排除）；类别 {cats}")

    embedder = OllamaEmbedder(args.embed_model)
    reranker = None if args.no_rerank else CrossEncoderReranker(args.reranker)
    modes: list[tuple[str, str, bool]] = [
        ("bm25", "bm25", False),
        ("dense", "dense", False),
        ("hybrid", "hybrid", False),
    ]
    if reranker is not None:
        modes.append(("hybrid+rerank", "hybrid", True))

    rows: list[list] = []
    for cs in chunk_sizes:
        store = HybridRAGStore(
            Path(args.cache_dir) / "stores", chunk_size=cs, embedder=embedder, pool=args.pool
        )
        rec: dict[tuple, list[float]] = defaultdict(list)
        tok: dict[tuple, list[int]] = defaultdict(list)

        for cid in sorted({q.conv_id for q in eval_qas}):
            store.build_or_load(cid, convs[cid])
            chunk_ids = [set(_ID_RE.findall(c["text"])) for c in store.chunks]
            chunk_tok = [estimate_context_tokens([c["text"]]) for c in store.chunks]
            for q in (x for x in eval_qas if x.conv_id == cid):
                want = set(evidence_ids(q.evidence))
                for label, mode, use_rr in modes:
                    store.mode = mode
                    store.reranker = reranker if use_rr else None
                    ranked = store.rank(q.question)
                    for k in ks:
                        top = ranked[:k]
                        got = set().union(*(chunk_ids[i] for i in top)) if top else set()
                        rec[(label, k, q.category)].append(len(want & got) / len(want))
                        tok[(label, k)].append(sum(chunk_tok[i] for i in top))

        print(f"\n== chunk_size={cs} ==")
        header = f"{'method':<15}{'k':>4}{'tokens':>8}{'macro':>8}  " + "  ".join(f"{c[:11]:>11}" for c in cats)
        print(header)
        for label, _, _ in modes:
            for k in ks:
                per = [float(np.mean(rec[(label, k, c)])) if rec[(label, k, c)] else float("nan") for c in cats]
                macro = float(np.nanmean(per))
                avg_tok = float(np.mean(tok[(label, k)]))
                print(f"{label:<15}{k:>4}{avg_tok:>8.0f}{macro:>8.3f}  " + "  ".join(f"{p:>11.3f}" for p in per))
                rows.append([cs, label, k, round(avg_tok), round(macro, 4)] + [round(p, 4) for p in per])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chunk_size", "method", "k", "avg_tokens", "macro_recall"] + [f"recall_{c}" for c in cats])
        w.writerows(rows)
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
