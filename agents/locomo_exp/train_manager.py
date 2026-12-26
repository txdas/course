"""用 GRPO 训练记忆管理器（纯 PyTorch + transformers + peft，不依赖 TRL）。

流程：每步取若干个训练样本（记忆库快照 + 新对话窗口）；对每个样本从当前策略采样 G 个操作序列，
用环境算奖励（应用操作后，问题能否被检索到的记忆回答），组内标准化得到优势，做策略梯度更新。
只训练 LoRA；参考策略 = 关闭适配器的基座模型（用于 KL 项）。

本文件自包含训练环境（奖励、训练样本构造）与 GRPO；记忆库、操作解析、提示词、管理器后端复用
managed_store.py，保证训练和推理是同一套语义。

用法：
    python train_manager.py --data locomo10.json --model Qwen/Qwen2.5-0.5B-Instruct --out outputs/mgr_rl_v1
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from managed_store import (HFManager, MemoryBank, VerbatimManager, apply_completion, apply_ops, fmt_entry,
                           make_windows, parse_ops, render_prompt, turn_dicts, verbatim_completion, window_messages,
                           load_hf)
from schemas import QAItem, Turn
from stores import evidence_ids
from timeutil import fmt_date, parse_session_date


# ---------------------------------------------------------------- 训练环境：奖励
READER_SYSTEM = (
    "You answer questions about past conversations using only the given memory evidence. "
    "Reply in English with a short phrase, no explanation. "
    "Convert relative dates (e.g. 'yesterday') to absolute dates using the dates shown. "
    "If the evidence does not contain the answer, reply exactly: No information available."
)


_ARTICLES = {"a", "an", "the", "and"}


def norm_tokens(s: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9]+", " ", s.lower().replace(",", "")).split() if w not in _ARTICLES]


class ContainScorer:
    """问题的标准答案词有多少出现在检索到的记忆里（词级召回，快速且确定）。"""

    def __call__(self, question: str, gold: str, category: str, entries: list[dict]) -> float:
        if category == "open_domain":
            gold = gold.split(";")[0]
        g = set(norm_tokens(gold))
        if not g:
            return 0.0
        pool: set[str] = set()
        for e in entries:
            pool.update(norm_tokens(fmt_entry(e)))
        return len(g & pool) / len(g)


class ReaderScorer:
    """冻结的读者模型回答后计分；更慢，但更接近最终指标。llm 需有 chat(messages)->dict。"""

    def __init__(self, llm, score_fn=None) -> None:
        if score_fn is None:
            from metrics import score_answer as score_fn
        self.llm, self.score_fn = llm, score_fn

    def __call__(self, question: str, gold: str, category: str, entries: list[dict]) -> float:
        ev = "\n---\n".join(fmt_entry(e) for e in entries) or "(empty)"
        msgs = [{"role": "system", "content": READER_SYSTEM},
                {"role": "user", "content": f"Memory evidence:\n{ev}\n\nQuestion: {question}\nShort answer:"}]
        pred = self.llm.chat(msgs)["content"].strip()
        return float(self.score_fn(pred, gold, category))


@dataclass
class RewardConfig:
    k_ret: int = 5                 # 回答问题时检索的记忆条数
    size_coef: float = 0.02        # 每新增约 50 token 的惩罚，抑制"整段照搬"
    invalid_format: float = -0.5   # 输出无法解析为任何操作
    bad_op: float = 0.05           # 引用了不存在的 id / 条目过短
    junk: float = 0.05             # 多余或格式错误的行
    max_penalty: float = 0.3       # bad_op 与 junk 惩罚的上限
    resolve_dates: bool = True


@dataclass
class Instance:
    conv_id: str
    win_idx: int
    messages: list[dict]       # 管理器提示词
    bank: list[dict]           # 该时刻的记忆库快照（行为策略产生）
    window: list[dict]         # 新对话窗口
    window_ids: list[str]
    timestamp: str
    questions: list[dict]      # {"question","answer","category","cur"}


def compute_reward(inst: Instance, completion: str, scorer, cfg: RewardConfig | None = None) -> dict:
    cfg = cfg or RewardConfig()
    parsed = parse_ops(completion)
    if not parsed.ok:
        return {"reward": cfg.invalid_format, "valid": False, "ops": Counter(), "score": 0.0}
    bank = MemoryBank(inst.bank)
    base = parse_session_date(inst.timestamp)
    date = fmt_date(base) if base else inst.timestamp
    st = apply_ops(bank, parsed, window_ids=inst.window_ids, date=date, base=base, resolve_dates=cfg.resolve_dates)
    scores = [scorer(q["question"], q["answer"], q["category"], bank.search(q["question"], cfg.k_ret))
              for q in inst.questions]
    score = sum(scores) / len(scores) if scores else 0.0
    fmt_pen = min(cfg.max_penalty, cfg.bad_op * (st["bad_op"] + st["bad_ref"]) + cfg.junk * (parsed.junk + parsed.truncated))
    size_pen = cfg.size_coef * (st["added_chars"] / 4.0) / 50.0
    ops = Counter({k: v for k, v in st.items() if k in ("add", "update", "delete", "bad_op", "bad_ref")})
    if parsed.noop and not parsed.ops:
        ops["noop"] += 1
    return {"reward": score - fmt_pen - size_pen, "valid": True, "ops": ops, "score": score}


# ---------------------------------------------------------------- 训练样本构造
def build_instances(conv_id: str, turns: list[Turn], qas: list[QAItem], manager, *, window: int = 6,
                    k_sim: int = 5, max_cur: int = 3, max_prev: int = 2, seed: int = 0,
                    resolve_dates: bool = True, fallback_verbatim: bool = True) -> list[Instance]:
    """顺序处理一段对话：行为策略（manager）决定记忆库如何演化；
    每个含"有标准证据的问题"的窗口生成一个训练样本。

    问题归属于它的最后一个证据窗口（此时所有证据都已出现）；
    再抽少量更早的问题一起评估，惩罚破坏旧记忆的 UPDATE/DELETE。
    """
    windows = make_windows(turns, window)
    dia2win = {t.dia_id: i for i, w in enumerate(windows) for t in w if t.dia_id}
    by_last: dict[int, list[QAItem]] = defaultdict(list)
    for q in qas:
        if q.conv_id != conv_id or q.category == "adversarial" or not norm_tokens(q.answer):
            continue
        wins = [dia2win[e] for e in evidence_ids(q.evidence) if e in dia2win]
        if wins:
            by_last[max(wins)].append(q)

    rng = random.Random(seed)
    bank, done_q, out = MemoryBank(), [], []
    for t, w in enumerate(windows):
        messages = window_messages(bank, w, k_sim)
        cur = by_last.get(t, [])
        if cur:
            cur_s = rng.sample(cur, min(max_cur, len(cur)))
            prev_s = rng.sample(done_q, min(max_prev, len(done_q)))
            out.append(Instance(
                conv_id=conv_id, win_idx=t, messages=messages, bank=bank.snapshot(), window=turn_dicts(w),
                window_ids=[x.dia_id for x in w if x.dia_id], timestamp=w[0].timestamp,
                questions=[{"question": q.question, "answer": q.answer, "category": q.category, "cur": True} for q in cur_s]
                          + [{"question": q.question, "answer": q.answer, "category": q.category, "cur": False} for q in prev_s],
            ))
        done_q.extend(cur)
        completion = manager.generate(messages, w)
        parsed, _ = apply_completion(bank, completion, w, resolve_dates)
        if not parsed.ok and fallback_verbatim:
            apply_completion(bank, VerbatimManager().generate(messages, w), w, resolve_dates)
    return out


def save_instances(path: str | Path, insts: list[Instance]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(i) for i in insts], ensure_ascii=False), encoding="utf-8")


def load_instances(path: str | Path) -> list[Instance]:
    return [Instance(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]



@dataclass
class GRPOConfig:
    group_size: int = 8
    temperature: float = 1.0
    max_new_tokens: int = 160
    beta: float = 0.02          # KL 系数，0 表示不用参考策略
    clip_eps: float = 0.2
    mu: int = 1                 # 每批样本重复更新的次数；1 即严格同策略
    micro_batch: int = 4        # 一个组内分几块做前向/反向，省显存
    grad_clip: float = 1.0


# ---------------------------------------------------------------- 采样与对数概率
def encode_prompt(tok, messages: list[dict], device) -> torch.Tensor:
    return tok(render_prompt(tok, messages), return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)


def eos_token_ids(model, tok) -> list[int]:
    gc_ = getattr(model, "generation_config", None)
    e = getattr(gc_, "eos_token_id", None) if gc_ is not None else None
    if e is None:
        e = tok.eos_token_id
    if e is None:
        return []
    return [e] if isinstance(e, int) else list(e)


def pad_token_id(tok, eos_ids: list[int]) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]


def completion_mask(comp: torch.Tensor, eos_ids: list[int]) -> torch.Tensor:
    """每行保留到第一个结束符（含）为止的位置。"""
    G, T = comp.shape
    is_eos = torch.zeros_like(comp, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= comp == e
    first = torch.where(is_eos.any(1), is_eos.int().argmax(1), torch.full((G,), T, device=comp.device))
    return (torch.arange(T, device=comp.device)[None] <= first[:, None]).long()


@torch.no_grad()
def sample_group(model, prompt_ids, cfg: GRPOConfig, eos_ids, pad_id):
    model.eval()
    G, Lp = cfg.group_size, prompt_ids.size(1)
    out = model.generate(
        input_ids=prompt_ids.expand(G, -1).contiguous(),
        attention_mask=torch.ones(G, Lp, dtype=torch.long, device=prompt_ids.device),
        do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
        max_new_tokens=cfg.max_new_tokens, pad_token_id=pad_id,
    )
    comp = out[:, Lp:]
    return comp, completion_mask(comp, eos_ids)


def seq_logprobs(model, prompt_ids, comp, mask, temperature: float) -> torch.Tensor:
    """逐 token 的对数概率（按采样温度缩放 logits，与采样分布一致）。形状 (G, T)。"""
    G, T = comp.shape
    Lp = prompt_ids.size(1)
    inp = torch.cat([prompt_ids.expand(G, -1), comp], dim=1)
    attn = torch.cat([torch.ones(G, Lp, dtype=mask.dtype, device=mask.device), mask], dim=1)
    logits = model(input_ids=inp, attention_mask=attn).logits[:, Lp - 1: Lp - 1 + T].float() / temperature
    return torch.log_softmax(logits, dim=-1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)


def decode_rows(tok, comp, mask) -> list[str]:
    return [tok.decode(comp[i][mask[i].bool()].tolist(), skip_special_tokens=True) for i in range(comp.size(0))]


# ---------------------------------------------------------------- GRPO 更新
def train_group(model, tok, inst: Instance, reward_fn, cfg: GRPOConfig, eos_ids, scale: float) -> dict:
    """对一个样本采样 G 个输出、算奖励与优势、反向传播（梯度累积，scale = 1/每步样本数）。"""
    device = next(model.parameters()).device
    ids = encode_prompt(tok, inst.messages, device)
    comp, mask = sample_group(model, ids, cfg, eos_ids, pad_token_id(tok, eos_ids))
    texts = decode_rows(tok, comp, mask)
    results = [reward_fn(inst, t) for t in texts]
    r = torch.tensor([x["reward"] for x in results], dtype=torch.float32, device=device)
    info = {"reward": float(r.mean()), "valid": sum(x["valid"] for x in results) / len(results),
            "len": float(mask.sum(1).float().mean()), "ops": sum((x["ops"] for x in results), Counter()),
            "score": sum(x["score"] for x in results) / len(results), "kl": 0.0, "skipped": False}
    std = r.std()
    if not torch.isfinite(std) or std < 1e-6:           # 整组奖励相同：没有可学习的信号
        info["skipped"] = True
        return info
    adv = (r - r.mean()) / (std + 1e-4)

    with torch.no_grad():
        ref = None
        if cfg.beta > 0:
            with model.disable_adapter():
                ref = seq_logprobs(model, ids, comp, mask, cfg.temperature)
        old = seq_logprobs(model, ids, comp, mask, cfg.temperature) if cfg.mu > 1 else None

    # 更新时保持 eval 模式（关闭 dropout），让更新用的分布与采样用的分布完全一致
    model.eval()
    G, kl_sum, kl_n = comp.size(0), 0.0, 0
    for _ in range(cfg.mu):
        for s in range(0, G, cfg.micro_batch):
            sl = slice(s, min(s + cfg.micro_batch, G))
            logp = seq_logprobs(model, ids, comp[sl], mask[sl], cfg.temperature)
            ratio = torch.exp(logp - (old[sl] if old is not None else logp.detach()))
            a = adv[sl].unsqueeze(1)
            tok_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a)
            m = mask[sl].float()
            if ref is not None:
                d = ref[sl] - logp
                kl = torch.exp(d) - d - 1                      # k3 估计
                tok_loss = tok_loss + cfg.beta * kl
                kl_sum += float(((kl * m).sum() / m.sum().clamp(min=1)).detach()) * (sl.stop - sl.start)
                kl_n += sl.stop - sl.start
            seq_loss = (tok_loss * m).sum(1) / m.sum(1).clamp(min=1)
            (seq_loss.sum() / G / cfg.mu * scale).backward()
    info["kl"] = kl_sum / kl_n if kl_n else 0.0
    return info


@torch.no_grad()
def evaluate(model, tok, insts: list[Instance], reward_fn, cfg: GRPOConfig, eos_ids, n: int | None = None) -> dict:
    model.eval()
    device = next(model.parameters()).device
    pad_id = pad_token_id(tok, eos_ids)
    rs, valid, scores = [], [], []
    for inst in insts[:n]:
        ids = encode_prompt(tok, inst.messages, device)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             repetition_penalty=1.0, max_new_tokens=cfg.max_new_tokens, pad_token_id=pad_id)
        res = reward_fn(inst, tok.decode(out[0, ids.size(1):].tolist(), skip_special_tokens=True))
        rs.append(res["reward"]); valid.append(res["valid"]); scores.append(res["score"])
    k = max(1, len(rs))
    return {"reward": sum(rs) / k, "valid": sum(valid) / k, "score": sum(scores) / k, "n": len(rs)}


def make_reward_fn(scorer, rcfg: RewardConfig):
    cache: dict = {}

    def fn(inst: Instance, text: str) -> dict:
        key = (inst.conv_id, inst.win_idx, text)
        if key not in cache:
            cache[key] = compute_reward(inst, text, scorer, rcfg)
        return cache[key]

    return fn


def wrap_lora(model, r: int, targets: list[str], init_adapter: str | None = None):
    from peft import LoraConfig, PeftModel, get_peft_model
    if init_adapter:
        return PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                            target_modules=targets, task_type="CAUSAL_LM"))


# ---------------------------------------------------------------- 主程序
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="LoCoMo JSON")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="outputs/mgr_rl")
    ap.add_argument("--dev-size", type=int, default=2, help="验证对话数（排序后最前面的）")
    ap.add_argument("--train-size", type=int, default=3, help="训练对话数（紧接验证对话之后）；其余对话留作测试，训练中不会碰")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--k-sim", type=int, default=5)
    ap.add_argument("--behavior", default="verbatim", choices=["verbatim", "hf"], help="构造记忆库状态用的行为策略")
    ap.add_argument("--behavior-adapter", default=None)
    ap.add_argument("--rebuild", action="store_true", help="忽略缓存的训练样本，重新构造")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--groups-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--mu", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--init-adapter", default=None, help="从已有适配器继续训练")
    ap.add_argument("--reward", default="contain", choices=["contain", "reader"])
    ap.add_argument("--reader-model", default="gemma4:e2b", help="--reward reader 时用 Ollama 里的这个模型作读者")
    ap.add_argument("--k-ret", type=int, default=5)
    ap.add_argument("--size-coef", type=float, default=0.02)
    ap.add_argument("--max-prompt-tokens", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, help="如 float32 / bfloat16；默认 cuda 用 bf16，其余 fp32")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    from loaders import load_locomo
    convs, qas = load_locomo(args.data)
    ids = sorted(convs)
    val_c, train_c = ids[: args.dev_size], ids[args.dev_size: args.dev_size + args.train_size]
    print(f"验证对话 {val_c}；训练对话 {train_c}；其余 {len(ids) - len(val_c) - len(train_c)} 段不参与训练")

    # --- 训练/验证样本（行为策略决定记忆库状态的分布）
    paths = {"train": out / "instances_train.json", "val": out / "instances_val.json"}
    if args.rebuild or not all(p.exists() for p in paths.values()):
        behavior = VerbatimManager() if args.behavior == "verbatim" else HFManager(args.model, adapter=args.behavior_adapter,
                                                                                    device=args.device, dtype=args.dtype)
        for split, cids in (("train", train_c), ("val", val_c)):
            insts: list[Instance] = []
            for cid in cids:
                insts += build_instances(cid, convs[cid], qas, behavior, window=args.window, k_sim=args.k_sim, seed=args.seed)
            save_instances(paths[split], insts)
        del behavior
        gc.collect()
    train_insts, val_insts = load_instances(paths["train"]), load_instances(paths["val"])

    # --- 模型
    model, tok, device = load_hf(args.model, args.device, args.dtype)
    cfg = GRPOConfig(group_size=args.group_size, temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                     beta=args.beta, clip_eps=args.clip_eps, mu=args.mu, micro_batch=args.micro_batch)
    n0 = len(train_insts)
    keep = lambda i: encode_prompt(tok, i.messages, "cpu").size(1) <= args.max_prompt_tokens
    train_insts, val_insts = [i for i in train_insts if keep(i)], [i for i in val_insts if keep(i)]
    print(f"训练样本 {len(train_insts)}（过长丢弃 {n0 - len(train_insts)}），验证样本 {len(val_insts)}")
    if not train_insts:
        raise SystemExit("没有可训练的样本：检查 loaders 是否读取了 dia_id、证据标注是否存在")

    model = wrap_lora(model, args.lora_r, args.lora_targets.split(","), args.init_adapter)
    eos_ids = eos_token_ids(model, tok)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)

    rcfg = RewardConfig(k_ret=args.k_ret, size_coef=args.size_coef)
    if args.reward == "contain":
        scorer = ContainScorer()
    else:
        from llm_client import CachedOllamaClient
        scorer = ReaderScorer(CachedOllamaClient(model=args.reader_model, cache_dir=out / "reader_cache",
                                                 temperature=0.0, num_ctx=4096, num_predict=64))
    reward_fn = make_reward_fn(scorer, rcfg)

    # --- 参照点：原文照搬基线 与 训练前的模型
    verb = sum(reward_fn(i, verbatim_completion(i.window))["reward"] for i in val_insts[: args.eval_n]) / max(1, min(args.eval_n, len(val_insts)))
    ev0 = evaluate(model, tok, val_insts, reward_fn, cfg, eos_ids, args.eval_n)
    print(f"[参照] 验证集 原文照搬基线 reward={verb:.4f}；训练前模型 reward={ev0['reward']:.4f} valid={ev0['valid']:.2f}")
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    log.write(json.dumps({"step": 0, "val_verbatim": verb, "val": ev0}, ensure_ascii=False) + "\n")
    best = ev0["reward"]

    order: list[int] = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = []
        for _ in range(args.groups_per_step):
            if not order:
                order = random.sample(range(len(train_insts)), len(train_insts))
            batch.append(train_insts[order.pop()])
        opt.zero_grad(set_to_none=True)
        infos = [train_group(model, tok, inst, reward_fn, cfg, eos_ids, 1.0 / len(batch)) for inst in batch]
        if not all(i["skipped"] for i in infos):
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
        rec = {
            "step": step,
            "reward": sum(i["reward"] for i in infos) / len(infos),
            "score": sum(i["score"] for i in infos) / len(infos),
            "valid": sum(i["valid"] for i in infos) / len(infos),
            "len": sum(i["len"] for i in infos) / len(infos),
            "kl": sum(i["kl"] for i in infos) / len(infos),
            "skipped": sum(i["skipped"] for i in infos),
            "ops": dict(sum((i["ops"] for i in infos), Counter())),
            "sec": round(time.time() - t0, 1),
        }
        if step % args.eval_every == 0 or step == args.steps:
            rec["val"] = evaluate(model, tok, val_insts, reward_fn, cfg, eos_ids, args.eval_n)
            if rec["val"]["reward"] > best:
                best = rec["val"]["reward"]
                model.save_pretrained(out / "adapter_best")
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        print(f"step {step:>4} reward={rec['reward']:.3f} score={rec['score']:.3f} valid={rec['valid']:.2f} "
              f"len={rec['len']:.0f} kl={rec['kl']:.4f} skipped={rec['skipped']}/{len(infos)} ops={rec['ops']}"
              + (f" | val={rec['val']['reward']:.3f}" if "val" in rec else ""))
    model.save_pretrained(out / "adapter")
    print(f"完成：最后的适配器在 {out / 'adapter'}；验证集最佳在 {out / 'adapter_best'}（reward={best:.4f}）")


if __name__ == "__main__":
    main()
