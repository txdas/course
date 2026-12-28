from __future__ import annotations

import argparse
import json
import sys
import re
import logging
import traceback
from pathlib import Path
from typing import Any
from metrics_bleu import bleu1
from tqdm import tqdm

from llm_client import LLMClient,CachedOpenAIClient,CachedOllamaClient
from loaders import load_locomo, split_dev_test
from metrics import summarize_records,save_records,token_f1
from schemas import EvalRecord
from stores import BaseMemoryStore, NaiveRAGStore, StructuredMemoryStore, estimate_context_tokens
from metrics import save_records, summarize_records, score_answer
from stores import (BaseMemoryStore, FullContextStore, NaiveRAGStore, OracleEvidenceStore,
                    StructuredMemoryStore, estimate_context_tokens, evidence_ids,
                    render_full_context)
from functools import lru_cache
from retrieval import CrossEncoderReranker, OllamaEmbedder
from stores import HybridRAGStore   # 加到原有的 stores 导入里
from extractive_store import ExtractiveMemoryStore
from hier_store import HierTimeStore
from agentic import AgenticReader, CachedOllamaToolClient, answer_question_agentic
from memoryos_store import MemoryOSConfig, MemoryOSStore
from mem0_store import Mem0Store

@lru_cache(maxsize=None)
def get_mem0_llm(model: str, cache_dir: str) -> CachedOllamaClient:
    return CachedOllamaClient(model=model, cache_dir=Path(cache_dir) / "llm_mem0",
                              temperature=0.0, num_ctx=8192, num_predict=256)


@lru_cache(maxsize=None)
def get_extract_llm(model: str, cache_dir: str) -> CachedOllamaClient:
    return CachedOllamaClient(model=model, cache_dir=Path(cache_dir) / "llm_extract",
                              temperature=0.0, num_ctx=8192, num_predict=1024)

@lru_cache(maxsize=None)
def get_tree_llm(model: str, cache_dir: str) -> CachedOllamaClient:
    return CachedOllamaClient(model=model, cache_dir=Path(cache_dir) / "llm_tree",
                              temperature=0.0, num_ctx=8192, num_predict=320)

@lru_cache(maxsize=None)
def get_embedder(model: str) -> OllamaEmbedder:
    return OllamaEmbedder(model)

@lru_cache(maxsize=None)
def get_reranker(name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(name)

@lru_cache(maxsize=None)
def get_mos_llm(model: str, cache_dir: str) -> CachedOllamaClient:
    return CachedOllamaClient(model=model, cache_dir=Path(cache_dir) / "llm_memoryos",
                              temperature=0.0, num_ctx=8192, num_predict=200)





logger = logging.getLogger("locomo_exp")
logger.setLevel(logging.INFO)


if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(handler)

# 若已有 root handler，避免同一条 INFO 被打印两遍
logger.propagate = False
logging.getLogger("httpx").setLevel(logging.WARNING)

SYSTEM_PROMPT = (
    "You answer questions about past conversations using only the given memory evidence. "
    "Reply in English with a short phrase, no explanation. "
    "Convert relative dates (e.g. 'yesterday') to absolute dates using the timestamps. "
    "If the evidence does not contain the answer, reply exactly: No information available."
)
CATEGORY_MAP = {"1": "multi_hop", "2": "temporal", "3": "open_domain",
                "4": "single_hop", "5": "adversarial"}



def configure_logging(log_path: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def load_existing_records(records_path: Path) -> tuple[list[EvalRecord], set[tuple[str, str]]]:
    """读取已有 records JSONL，返回记录列表与已完成 (method, qid) 集合。"""
    records: list[EvalRecord] = []
    done_keys: set[tuple[str, str]] = set()
    if not records_path.exists():
        return records, done_keys

    valid_fields = {f for f in EvalRecord.__dataclass_fields__}
    with records_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
                filtered = {k: v for k, v in data.items() if k in valid_fields}
                rec = EvalRecord(**filtered)
                records.append(rec)
                done_keys.add((rec.method, rec.qid))
            except Exception as exc:
                logger.warning("跳过损坏的历史记录 %s:%d (%s)", records_path, line_no, exc)
    return records, done_keys


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def answer_question(llm, store, method, qa, top_k=5, max_context_tokens=3000) -> EvalRecord:
    contexts = store.retrieve_for(qa, top_k=top_k)
    if store.unbounded:
        kept, used = contexts, estimate_context_tokens(contexts)
    else:
        kept, used = [], 0
        for c in contexts:
            c_tok = estimate_context_tokens([c])
            if kept and used + c_tok > max_context_tokens:
                break
            kept.append(c)
            used += c_tok

    joined = "\n---\n".join(kept)
    ids = evidence_ids(qa.evidence)
    recall = (
        sum(bool(re.search(re.escape(e) + r"(?!\d)", joined)) for e in ids) / len(ids)
        if ids else -1.0
    )

    # 证据在前、问题在后：同一段对话的相邻问题共享长前缀，便于服务端复用缓存
    user_prompt = f"Memory evidence:\n{joined}\n\nQuestion: {qa.question}\nShort answer:"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    resp = llm.chat(messages)
    pred = resp["content"].strip()
    if not pred:
        raise RuntimeError("empty response")

    return EvalRecord(
        qid=qa.qid, conv_id=qa.conv_id, category=qa.category, method=method,
        question=qa.question, gold_answer=qa.answer, pred_answer=pred,
        f1=score_answer(pred, qa.answer, qa.category),
        prompt_tokens=resp["prompt_tokens"], completion_tokens=resp["completion_tokens"],
        total_tokens=resp["total_tokens"], retrieved_tokens=used,
        extra={"bleu1": bleu1(pred, qa.answer, qa.category)},
        evidence_recall=recall, done_reason=resp.get("done_reason", ""),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="LoCoMo JSON 路径")
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--dev-size", type=int, default=2)
    parser.add_argument("--local",action="store_true",default=True)
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--base_url", default="http://localhost:11434/v1")
    parser.add_argument("--api_key", default="ollama")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-context-tokens", type=int, default=3000)
    parser.add_argument("--cache-dir", default="caches")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--log-every", type=int, default=25, help="每 N 条打印一次进度日志")
    parser.add_argument("--no-resume", action="store_true", help="忽略已有记录并重新生成 records JSONL")
    parser.add_argument("--dry-run", action="store_true", help="只验证加载与建库缓存，不请求 LLM")
    parser.add_argument("--methods", default="naive_rag,structured_mem,full_context,oracle_evidence")
    parser.add_argument("--num-ctx", type=int, default=8192, help="检索类方法的上下文长度")
    parser.add_argument("--embed-model", default="bge-m3")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--pool", type=int, default=30)
    parser.add_argument("--extract-model", default=None, help="默认与 --model 相同")
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument("--policy", default="keep_all", choices=["keep_all", "supersede"])
    parser.add_argument("--raw-k", type=int, default=2)
    parser.add_argument("--tree-model", default=None, help="给了才在建库时生成摘要")
    parser.add_argument("--segmentation", default="semantic", choices=["semantic", "fixed"])
    parser.add_argument("--agent-mode", default="tools", choices=["tools", "json"])
    parser.add_argument("--max-searches", type=int, default=4)
    parser.add_argument("--agent-top-k", type=int, default=3)
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--trace", action="store_true", help="保存智能体检索轨迹")
    parser.add_argument("--mos-theta", type=float, default=0.6)
    parser.add_argument("--mos-chain", action="store_true")
    parser.add_argument("--mos-model", default=None, help="建库用的模型，默认同 --model")
    parser.add_argument("--mem0-model", default=None, help="建库用的模型，默认同 --model")



    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    tag = f"{args.split}_{args.model.replace(':', '-').replace('/', '-')}_k{args.top_k}_ctx{args.max_context_tokens}"
    records_path = out_dir / f"records_{tag}.jsonl"
    errors_path  = out_dir / f"errors_{tag}.jsonl"
    log_path     = out_dir / f"run_{tag}.log"
    summary_path = out_dir / f"summary_{tag}.json"
    configure_logging(log_path)

    conversations, qas = load_locomo(args.data)
    conv_ids = sorted(conversations.keys())
    dev_qas, test_qas = split_dev_test(conv_ids, qas, dev_size=args.dev_size)
    target_qas = dev_qas if args.split == "dev" else test_qas if args.split == "test" else qas
    cache = Path(args.cache_dir)
    if args.local:
        llm = CachedOllamaClient(model=args.model, cache_dir=Path(args.cache_dir) / "llm", temperature=0.0)
    else:
        llm = CachedOpenAIClient(model=args.model, base_url=args.base_url, api_key=args.api_key, cache_dir=Path(args.cache_dir) / "llm", temperature=0.0)
    stores_dir = cache / "stores"
    def make_mos(**flags) -> MemoryOSStore:
        return MemoryOSStore(stores_dir, llm=get_mos_llm(args.mos_model or args.model, args.cache_dir),
                             embedder=get_embedder(args.embed_model),
                             cfg=MemoryOSConfig(theta=args.mos_theta, use_chain=args.mos_chain), **flags)
    def make_mem0(**kw) -> Mem0Store:
        return Mem0Store(stores_dir, llm=get_mem0_llm(args.mem0_model or args.model, args.cache_dir),
                            embedder=get_embedder(args.embed_model), **kw)
    factories = {
        "naive_rag": lambda: NaiveRAGStore(stores_dir, chunk_size=args.chunk_size),
        "structured_mem": lambda: StructuredMemoryStore(stores_dir, llm=llm, chunk_size=args.chunk_size),
        "full_context": lambda: FullContextStore(stores_dir),
        "oracle_evidence": lambda: OracleEvidenceStore(stores_dir),
        "hybrid_rag": lambda: HybridRAGStore(
            stores_dir, chunk_size=args.chunk_size,
            embedder=get_embedder(args.embed_model), pool=args.pool),
        "hybrid_rerank": lambda: HybridRAGStore(
            stores_dir, chunk_size=args.chunk_size,
            embedder=get_embedder(args.embed_model),
            reranker=get_reranker(args.reranker), pool=args.pool),
        "extractive_mem": lambda: ExtractiveMemoryStore(
            stores_dir, extract_llm=get_extract_llm(args.extract_model or args.model, args.cache_dir),
            embedder=get_embedder(args.embed_model), window=args.window, policy=args.policy,
            raw_k=args.raw_k, pool=args.pool),
        "extractive_rerank": lambda: ExtractiveMemoryStore(
            stores_dir, extract_llm=get_extract_llm(args.extract_model or args.model, args.cache_dir),
            embedder=get_embedder(args.embed_model), reranker=get_reranker(args.reranker),
            window=args.window, policy=args.policy, raw_k=args.raw_k, pool=args.pool),
        "tree_mem": lambda: HierTimeStore(
            stores_dir, embedder=get_embedder(args.embed_model),
            llm=get_tree_llm(args.tree_model, args.cache_dir) if args.tree_model else None,
            segmentation=args.segmentation, pool=args.pool),
        "agent_hybrid": lambda: factories["hybrid_rag"](),
        "agent_extractive": lambda: factories["extractive_mem"](),
        "agent_tree": lambda: factories["tree_mem"](),
        "memoryos": lambda: make_mos(),
        "memoryos_no_lpm": lambda: make_mos(use_lpm=False),
        "memoryos_no_stm": lambda: make_mos(use_stm=False),
        "memoryos_mtm_only": lambda: make_mos(use_stm=False, use_lpm=False),
        "mem0": lambda: make_mem0(),
        "mem0g": lambda: make_mem0(graph=True),
    }
    stores = {m: factories[m]() for m in (x.strip() for x in args.methods.split(",")) if m}
    agent = None
    if any(m.startswith("agent_") for m in stores):
        cls = CachedOllamaToolClient if args.agent_mode == "tools" else CachedOllamaClient
        agent_llm = cls(model=args.model, cache_dir=cache / "llm_agent", temperature=0.0,
                        num_ctx=12288, num_predict=256)
        agent = AgenticReader(agent_llm, mode=args.agent_mode, max_searches=args.max_searches,
                              top_k=args.agent_top_k, seed_search=not args.no_seed)
    trace_path = out_dir / f"traces_{args.split}.jsonl" if args.trace else None


    target_convs = sorted({q.conv_id for q in target_qas})        # 原有

    # 全文基线需要更大的 num_ctx：按最长对话的估计 token 数推算，并留 30% 余量
    llms: dict[str, LLMClient] = {}
    if "full_context" in stores:
        longest = max(estimate_context_tokens([render_full_context(conversations[c])]) for c in target_convs)
        full_ctx = (int(longest * 1.3 + 1024) // 4096 + 1) * 4096
        logger.info("full_context：估计最长 %d token，num_ctx 设为 %d", longest, full_ctx)
        llms["full_context"] = CachedOllamaClient(model=args.model, cache_dir=cache / "llm",
                                                  temperature=0.0, num_ctx=full_ctx, num_predict=128)
    for name, store in stores.items():
        for cid in target_convs:
            store.build_or_load(cid, conversations[cid])

    if args.dry_run:
        logger.info(
            "Dry-run 完成: %d convs, %d QAs total; split=%s (%d QAs).",
            len(conversations),
            len(qas),
            args.split,
            len(target_qas),
        )
        return

    if args.no_resume:
        for p in (records_path, errors_path):
            if p.exists():
                p.unlink()
        all_records: list[EvalRecord] = []
        done_keys: set[tuple[str, str]] = set()
    else:
        all_records, done_keys = load_existing_records(records_path)
        if done_keys:
            logger.info("断点续跑已加载 %d 条历史记录，将跳过已完成任务。", len(done_keys))

    tasks = [(m, s, qa) for m, s in stores.items() for qa in target_qas[:100]
             if not (m == "oracle_evidence" and qa.category == "adversarial")]
    total_tasks = len(tasks)
    skipped = 0
    succeeded = 0
    failed = 0

    iterator = (
        tqdm(tasks, desc=f"eval[{args.split}]", unit="qa")
        if tqdm is not None
        else tasks
    )
    loaded: dict[str, str | None] = {m: None for m in stores}

    for idx, (method, store, qa) in enumerate(iterator, start=1):
        key = (method, qa.qid)
        if key in done_keys:
            skipped += 1
            continue

        try:
            if loaded[method] != qa.conv_id:          # 切换到该题所属的对话
                store.build_or_load(qa.conv_id, conversations[qa.conv_id])
                loaded[method] = qa.conv_id
            if method.startswith("agent_"):
                rec = answer_question_agentic(agent, store, method, qa, trace_path=trace_path)
            else:
                rec = answer_question(llm=llms.get(method, llm), store=store, method=method, qa=qa,
                                        top_k=args.top_k, max_context_tokens=args.max_context_tokens)
            all_records.append(rec)
            done_keys.add(key)
            append_jsonl(records_path, rec.__dict__)
            succeeded += 1
        except Exception as exc:
            failed += 1
            err_payload = {
                "method": method,
                "qid": qa.qid,
                "conv_id": qa.conv_id,
                "category": qa.category,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=5),
            }
            append_jsonl(errors_path, err_payload)
            logger.error("跳过失败样本 [%s | %s]: %s: %s", method, qa.qid, type(exc).__name__, exc)

        if args.log_every > 0 and (idx % args.log_every == 0 or idx == total_tasks):
            avg_f1 = (sum(r.f1 for r in all_records) / len(all_records)) if all_records else 0.0
            logger.info(
                "进度 %d/%d | 新增成功=%d 跳过=%d 失败=%d | 累计记录=%d 均值F1=%.4f",
                idx,
                total_tasks,
                succeeded,
                skipped,
                failed,
                len(all_records),
                avg_f1,
            )

    # 若之前有历史记录且本次未新增，仍确保输出文件存在；并刷新汇总报表
    if not records_path.exists():
        save_records(all_records, records_path)

    summary = summarize_records(all_records) if all_records else {}
    summary_path = out_dir / f"summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "评测结束: 累计成功=%d, 本次跳过=%d, 本次失败=%d, 汇总已写入 %s",
        len(all_records),
        skipped,
        failed,
        summary_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
