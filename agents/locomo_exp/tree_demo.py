"""检查记忆树的分段和摘要质量，并可选地试一个问题。

用法：
    python tree_demo.py --data locomo10.json --conv conv-26 --sessions 3
    python tree_demo.py --data locomo10.json --conv conv-26 --sessions 3 --model gemma4:e2b   # 同时生成摘要
    python tree_demo.py --data locomo10.json --sessions 3 --query "When did Caroline go to the support group?"
先用 --sessions 取前几个会话，确认 episode 边界大致落在话题转换处，再全量建库。
"""
from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path

from hier_store import HierTimeStore
from llm_client import CachedOllamaClient
from loaders import load_locomo
from retrieval import OllamaEmbedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conv", default=None, help="默认取排序后的第一段对话")
    ap.add_argument("--sessions", type=int, default=3, help="只取前几个会话")
    ap.add_argument("--model", default=None, help="给了才生成摘要；不给则只看分段")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--segmentation", default="semantic", choices=["semantic", "fixed"])
    ap.add_argument("--query", default=None)
    ap.add_argument("--cache-dir", default="caches")
    args = ap.parse_args()

    convs, _ = load_locomo(args.data)
    cid = args.conv or sorted(convs)[0]
    keep = [sid for sid, _ in groupby(t.session_id for t in convs[cid])][: args.sessions]
    turns = [t for t in convs[cid] if t.session_id in keep]

    llm = None
    if args.model:
        llm = CachedOllamaClient(model=args.model, cache_dir=Path(args.cache_dir) / "llm_tree",
                                 temperature=0.0, num_ctx=8192, num_predict=320)
    store = HierTimeStore(Path(args.cache_dir) / "stores", embedder=OllamaEmbedder(args.embed_model),
                          llm=llm, segmentation=args.segmentation)
    store._ingest(f"{cid}-demo", turns)          # 不写缓存，仅用于检查

    for si, s in enumerate(store.sessions):
        print(f"\n=== {s['session_id']} | {s['timestamp']} ===")
        if s["summary"]:
            print(f"  会话摘要：{s['summary']}")
        for ep in (e for e in store.episodes if e["session_idx"] == si):
            first, last = store.lines[ep["start"]], store.lines[ep["end"] - 1]
            print(f"  - episode {first.split(']')[0][1:]}..{last.split(']')[0][1:]}（{ep['end'] - ep['start']} 轮）")
            if ep["summary"]:
                print(f"      摘要：{ep['summary']}")
            print(f"      首句：{first[:90]}")
    print(f"\n统计：{dict(store.stats)}")

    if args.query:
        print(f"\n== 问题：{args.query} ==")
        for item in store.retrieve(args.query, top_k=3):
            print(item, "\n")


if __name__ == "__main__":
    main()
