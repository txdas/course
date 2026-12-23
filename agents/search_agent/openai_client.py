import argparse
import csv
import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from openai import OpenAI
from pyserini.search.lucene import LuceneSearcher

PROMPT = """You are a deep research agent. Use the search tool repeatedly to answer the question.
Finish with:
Explanation: ...
Exact Answer: ...
Confidence: 0-100%

Question: {q}"""

TOOLS = [{"type": "function", "function": {
    "name": "search",
    "description": "Search the corpus and return the top documents.",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string"}},
                   "required": ["query"]}}}]


_print_lock = threading.Lock()

def log(msg):
    with _print_lock:
        print(msg, file=sys.stderr, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="BrowseComp-Plus search agent on Ollama (Chat Completions)")
    # 模型与服务
    p.add_argument("--model", required=True, help="Ollama 模型名，如 qwen3-32k")
    p.add_argument("--model-url", default="http://localhost:11434/v1")
    p.add_argument("--api-key", default="ollama")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=4096, help="单次回复的最大生成长度")
    # 检索
    p.add_argument("--index-path", required=True, help="如 indexes/bm25/")
    p.add_argument("--k", type=int, default=5, help="每次搜索返回的文档数")
    p.add_argument("--snippet-chars", type=int, default=2000, help="每篇文档截断的字符数")
    # 智能体循环
    p.add_argument("--max-turns", type=int, default=10, help="最多交互轮数")
    # 数据与输出
    p.add_argument("--query-file", default="topics-qrels/queries.tsv", help="TSV：query_id<TAB>query")
    p.add_argument("--query", default=None, help="只跑单个问题（调试用）")
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    p.add_argument("--output-dir", required=True, help="如 runs/bm25/qwen3-8b")
    p.add_argument("--num-threads", type=int, default=1, help="Ollama 上建议保持 1")
    p.add_argument("--quiet", action="store_true", help="不打印每轮的详细进度，只显示题目级进度")
    p.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    p.add_argument("--dense-index-glob", default="indexes/qwen3-embedding-0.6b/*.pkl",
                   help="dense 模式下向量分片的 glob")
    p.add_argument("--dense-model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--query-max-len", type=int, default=512)
    return p.parse_args()


def make_search_fn(args):
    if args.retriever == "dense":
        from dense_searcher import DenseSearcher      # 与本脚本同在 search_agent/ 目录
        ds = DenseSearcher(args.dense_index_glob, args.index_path,
                           args.dense_model, args.query_max_len)
        return lambda query: ds.search(query, k=args.k)

    searcher = LuceneSearcher(args.index_path)

    def search(query):
        hits = searcher.search(query, k=args.k)
        out = []
        for h in hits:
            raw = searcher.doc(h.docid).raw()
            try:
                text = json.loads(raw).get("contents", raw)
            except Exception:
                text = raw
            out.append({"docid": h.docid, "score": float(h.score), "text": text})
        return out

    return search


def run_one(args, client, search, qid, question):
    say = (lambda *_: None) if args.quiet else log
    msgs = [{"role": "user", "content": PROMPT.format(q=question)}]
    docids, n_search, answer, status = set(), 0, "", "incomplete"
    t0 = time.time()
    for turn in range(1, args.max_turns + 1):
        say(f"[{qid}] 第 {turn}/{args.max_turns} 轮 | 已搜索 {n_search} 次 | "
            f"已用时 {time.time() - t0:.0f}s | 等待模型生成...")
        m = client.chat.completions.create(
            model=args.model, messages=msgs, tools=TOOLS,
            temperature=args.temperature, max_tokens=args.max_tokens,
        ).choices[0].message
        msgs.append(m.model_dump(exclude_none=True))
        if not m.tool_calls:
            answer, status = m.content or "", "completed"
            say(f"[{qid}] 模型给出最终回答，在第 {turn} 轮结束")
            break
        for tc in m.tool_calls:
            try:
                q = json.loads(tc.function.arguments)["query"]
                say(f"[{qid}]   搜索: {q[:80]}")
                hits = search(q)
                n_search += 1
                docids.update(str(h["docid"]) for h in hits)
                content = json.dumps(
                    [{"docid": h["docid"], "snippet": h["text"][:args.snippet_chars]} for h in hits],
                    ensure_ascii=False)
                say(f"[{qid}]   返回 {len(hits)} 篇文档")
            except Exception as e:
                content = f"Tool error: {e}"
                say(f"[{qid}]   工具错误: {e}")
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": content})
    else:
        say(f"[{qid}] 已达到 max-turns={args.max_turns}，没有得到最终回答")
    rec = {"query_id": qid, "tool_call_counts": {"search": n_search}, "status": status,
           "retrieved_docids": sorted(docids),
           "result": [{"type": "output_text", "output": answer}]}
    (Path(args.output_dir) / f"{qid}.json").write_text(json.dumps(rec, ensure_ascii=False),
                                                       encoding="utf-8")
    return qid, status, n_search, time.time() - t0


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=args.model_url, api_key=args.api_key)
    search = make_search_fn(args)

    if args.query:
        tasks = [("single", args.query)]
    else:
        with open(args.query_file, encoding="utf-8") as f:
            tasks = [(r[0], r[1]) for r in csv.reader(f, delimiter="\t")]
        if args.limit:
            tasks = tasks[:args.limit]
    tasks = [(qid, q) for qid, q in tasks if not (out / f"{qid}.json").exists()]  # 断点续跑
    print(f"待运行 {len(tasks)} 题", file=sys.stderr)

    total = len(tasks)
    with ThreadPoolExecutor(max_workers=args.num_threads) as ex:
        futs = [ex.submit(run_one, args, client, search, qid, q) for qid, q in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                qid, status, n_search, dt = f.result()
                log(f"==== 进度 {i}/{total} | {qid}: {status}, 搜索 {n_search} 次, 用时 {dt:.0f}s ====")
            except Exception as e:
                log(f"==== 进度 {i}/{total} | 失败: {e} ====")


if __name__ == "__main__":
    main()
