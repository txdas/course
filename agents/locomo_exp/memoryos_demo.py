"""检查 MemoryOS 的分段、摘要、长期记忆和检索结果，再决定是否全量建库（建库要调用很多次 LLM）。

用法：
    python memoryos_demo.py --data locomo10.json --conv conv-26 --sessions 4 --model gemma4:e2b
    python memoryos_demo.py --data locomo10.json --sessions 4 --model gemma4:e2b --theta 0.5 --query "When did Caroline go to the support group?"
重点看：段数是否合理（几乎每页一个段说明 theta 偏高；几乎全并成一个段说明偏低）、摘要是否忠实、
LPM 抽取出的事实是否靠谱。--sessions 不要取太少：STM 容量是 7 页，页数不够不会触发迁移。
"""
from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path

from llm_client import CachedOllamaClient
from loaders import load_locomo
from memoryos_store import MemoryOSConfig, MemoryOSStore
from retrieval import OllamaEmbedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conv", default=None, help="默认取排序后的第一段对话")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--theta", type=float, default=0.6)
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--chain", action="store_true", help="开启对话链（每页多 2 次 LLM 调用）")
    ap.add_argument("--query", default=None)
    ap.add_argument("--cache-dir", default="caches")
    args = ap.parse_args()

    convs, _ = load_locomo(args.data)
    cid = args.conv or sorted(convs)[0]
    keep = [sid for sid, _ in groupby(t.session_id for t in convs[cid])][: args.sessions]
    turns = [t for t in convs[cid] if t.session_id in keep]

    llm = CachedOllamaClient(model=args.model, cache_dir=Path(args.cache_dir) / "llm_memoryos", temperature=0.0,
                             num_ctx=8192, num_predict=200)
    store = MemoryOSStore(Path(args.cache_dir) / "stores", llm=llm, embedder=OllamaEmbedder(args.embed_model),
                          cfg=MemoryOSConfig(theta=args.theta, tau=args.tau, use_chain=args.chain))
    store._ingest(f"{cid}-demo", turns)          # 不写缓存，仅用于检查

    print(f"\n页数 {len(store.pages)}；STM 中剩 {len(store.stm)} 页；MTM 段数 {len(store.segments)}")
    for s in store.segments:
        first, last = store.pages[s["pages"][0]]["dia_ids"][0], store.pages[s["pages"][-1]]["dia_ids"][-1]
        print(f"\n- 段 {s['id']}：{len(s['pages'])} 页（{first}..{last}），热度 {store._heat(s):.2f}")
        print(f"    关键词：{', '.join(s['keywords'][:8])}")
        print(f"    摘要：{s['summary']}")
    for sp in store.speakers:
        print(f"\n[{sp}] 知识库 {len(store.kb[sp])} 条，特质 {len(store.traits[sp])} 条")
        for e in store.kb[sp][:5]:
            print(f"    - {e['text']}")
        for t in store.traits[sp][:3]:
            print(f"    * trait: {t}")
    print(f"\n统计：{dict(store.stats)}")

    if args.query:
        print(f"\n== 问题：{args.query} ==")
        for block in store.retrieve(args.query):
            print(block, "\n")


if __name__ == "__main__":
    main()
