"""用一个问题观察智能体的每一步检索，先确认工具调用/JSON 动作在你的模型和 Ollama 版本上能用。

用法：
    python agent_demo.py --data locomo10.json --model gemma4:e2b --mode tools
    python agent_demo.py --data locomo10.json --model gemma4:e2b --mode json --question "When did Caroline go to the support group?"
重点看：模型是否真的发起了追加检索、查询词是否合理、有没有重复查询，以及末尾统计里 bad_action 是否很多。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agentic import AgenticReader, CachedOllamaToolClient
from llm_client import CachedOllamaClient
from loaders import load_locomo
from retrieval import OllamaEmbedder
from stores import HybridRAGStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conv", default=None, help="默认取排序后的第一段对话")
    ap.add_argument("--question", default=None, help="不给则取该对话第一个非对抗题")
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--mode", default="tools", choices=["tools", "json"])
    ap.add_argument("--embed-model", default="bge-m3")
    ap.add_argument("--max-searches", type=int, default=4)
    ap.add_argument("--no-seed", action="store_true")
    ap.add_argument("--cache-dir", default="caches")
    args = ap.parse_args()

    convs, qas = load_locomo(args.data)
    cid = args.conv or sorted(convs)[0]
    question, gold = args.question, None
    if question is None:
        qa = next(q for q in qas if q.conv_id == cid and q.category != "adversarial")
        question, gold = qa.question, qa.answer

    store = HybridRAGStore(Path(args.cache_dir) / "stores", chunk_size=4, embedder=OllamaEmbedder(args.embed_model))
    store.build_or_load(cid, convs[cid])

    cls = CachedOllamaToolClient if args.mode == "tools" else CachedOllamaClient
    llm = cls(model=args.model, cache_dir=Path(args.cache_dir) / "llm_agent", temperature=0.0,
              num_ctx=12288, num_predict=256)
    agent = AgenticReader(llm, mode=args.mode, max_searches=args.max_searches, seed_search=not args.no_seed)
    res = agent.run(store, question)

    print(f"问题：{question}" + (f"\n标准答案：{gold}" if gold else ""))
    for t in res.trace:
        if t["step"] in ("seed", "search"):
            print(f"\n[{t['step']}] query = {t['query']!r}\n  {t['obs'][:300]!r}")
        else:
            print(f"\n[{t['step']}] {t.get('text', '')}")
    print(f"\n模型答案：{res.answer}")
    print(f"统计：追加检索 {len(res.queries)} 次 {res.queries}；forced={res.forced}；bad_action={res.bad_action}；"
          f"premature={res.premature}；prompt_tokens={res.prompt_tokens}；completion_tokens={res.completion_tokens}")


if __name__ == "__main__":
    main()
