"""先抽样检查抽取质量，再决定是否全量建库（全量建库要调用很多次 LLM）。

用法：
    python extract_demo.py --data locomo10.json --conv conv-26 --turns 18 --model gemma4:e2b
重点看三件事：事实是否忠实原文、时间换算是否合理、末尾统计里 parse_fail 占比是否很高。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from extractive_store import ExtractiveMemoryStore
from llm_client import CachedOllamaClient
from loaders import load_locomo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conv", default=None, help="默认取排序后的第一段对话")
    ap.add_argument("--turns", type=int, default=18, help="取该对话开头的多少轮")
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--cache-dir", default="caches")
    args = ap.parse_args()

    convs, _ = load_locomo(args.data)
    cid = args.conv or sorted(convs)[0]
    turns = convs[cid][: args.turns]

    llm = CachedOllamaClient(model=args.model, cache_dir=Path(args.cache_dir) / "llm_extract",
                             temperature=0.0, num_ctx=8192, num_predict=1024)
    store = ExtractiveMemoryStore(Path(args.cache_dir) / "stores", extract_llm=llm,
                                  embedder=None, window=args.window)

    print(f"== {cid} 前 {len(turns)} 轮原文 ==")
    for t in turns:
        print(f"[{t.dia_id}] {t.speaker}: {t.text}")
    facts = store.extract_only(turns)
    print(f"\n== 抽取结果（{len(facts)} 条）==")
    for f in facts:
        attr = f" <{f['attribute']}>" if f["attribute"] else ""
        print(f"- {f['fact']}{f['when']}{attr}  [session: {f['timestamp']} | ref: {','.join(f['ids'])}]")
    print(f"\n统计：{dict(store.stats)}")


if __name__ == "__main__":
    main()
