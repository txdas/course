"""检查 Mem0 的抽取与更新质量，再决定是否全量建库（建库每个消息对要调用多次 LLM）。

用法：
    python mem0_demo.py --data locomo10.json --conv conv-26 --sessions 3 --model gemma4:e2b
    python mem0_demo.py --data locomo10.json --sessions 3 --model gemma4:e2b --graph --query "When did Caroline go to the support group?"
重点看：
  - 记忆是否忠实于该说话人的原话（是否编造、是否把对方说的话算到本人头上）；
  - 统计里 update / delete / noop 的比例，以及 fallback_add（更新阶段输出无法解析）、bad_ref 是否很多；
  - 加 --graph 时，三元组是否合理、被标记失效的关系是否确实被新信息取代。
"""
from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path

from llm_client import CachedOllamaClient
from loaders import load_locomo
from mem0_store import Mem0Store
from retrieval import OllamaEmbedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conv", default=None, help="默认取排序后的第一段对话")
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--graph", action="store_true", help="同时构建 Mem0g 的图记忆")
    ap.add_argument("--shared", action="store_true", help="两位说话人共用一个记忆库")
    ap.add_argument("--resolve-dates", action="store_true")
    ap.add_argument("--query", default=None)
    ap.add_argument("--cache-dir", default="cache")
    args = ap.parse_args()

    convs, _ = load_locomo(args.data)
    cid = args.conv or sorted(convs)[0]
    keep = [sid for sid, _ in groupby(t.session_id for t in convs[cid])][: args.sessions]
    turns = [t for t in convs[cid] if t.session_id in keep]

    llm = CachedOllamaClient(model=args.model, cache_dir=Path(args.cache_dir) / "llm_mem0", temperature=0.0,
                             num_ctx=8192, num_predict=256)
    store = Mem0Store(Path(args.cache_dir) / "stores", llm=llm, embedder=OllamaEmbedder(args.embed_model),
                      graph=args.graph, per_speaker=not args.shared, resolve_dates=args.resolve_dates)
    store._ingest(f"{cid}-demo", turns)          # 不写缓存，仅用于检查

    for key, bank in store.banks.items():
        print(f"\n=== 记忆库 [{key}]：{len(bank.mem)} 条记忆 ===")
        for m in sorted(bank.mem.values(), key=lambda m: m["id"])[:15]:
            print(f"- [{m['date']}] {m['text']}   (ref: {','.join(m['refs'])})")
        if args.graph:
            valid = sum(t["valid"] for t in bank.triplets)
            print(f"  图：{len(bank.triplets)} 条三元组，其中有效 {valid}")
            for t in bank.triplets[:12]:
                print(f"    {'' if t['valid'] else '[失效] '}{t['s']} -[{t['r']}]-> {t['o']} ({t['date']})")
    print(f"\n摘要：{store.summary}")
    print(f"统计：{dict(store.stats)}")

    if args.query:
        print(f"\n== 问题：{args.query} ==")
        for block in store.retrieve(args.query):
            print(block, "\n")


if __name__ == "__main__":
    main()
