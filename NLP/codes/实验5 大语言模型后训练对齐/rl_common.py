"""
对齐算法公用模块（DPO / PPO / GRPO 共享）

只依赖 PyTorch + transformers（+ peft 提供 LoRA、datasets 读数据）。
包含：
  1. 环境 / 模型 / 分词器加载
  2. 数据加载（偏好对、纯 prompt）
  3. 序列打包（right padding + completion 掩码）
  4. 对数概率计算、掩码统计工具
  5. 采样（rollout）
  6. 优化器、日志等训练工具

注意：必须在 transformers / datasets 之前导入 config（它会设置 HF_HOME / HF_ENDPOINT）。
所有入口脚本只要第一行 `import rl_common as C` 即可保证这一点。
"""
# 必须先导入 config：它会设置 HF_HOME / HF_ENDPOINT，并定义默认保存目录
import config

config.ensure_dirs()

import contextlib
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ==========================================
# 1. 路径、设备、随机种子
# ==========================================
MODEL_ID = config.MODEL_ID
SFT_ADAPTER_DIR = str(config.SFT_ADAPTER_DIR)
DPO_ADAPTER_DIR = str(config.DPO_ADAPTER_DIR)
DPO_OUTPUT_DIR = str(config.DPO_OUTPUT_DIR)

# PPO / GRPO 的保存目录：config 里有就用 config 的，没有就放在 DPO 目录的同级
_OUT_ROOT = Path(DPO_ADAPTER_DIR).parent
PPO_ADAPTER_DIR = str(getattr(config, "PPO_ADAPTER_DIR", _OUT_ROOT / "ppo_final_aligned_model"))
GRPO_ADAPTER_DIR = str(getattr(config, "GRPO_ADAPTER_DIR", _OUT_ROOT / "grpo_final_aligned_model"))


def get_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# 2. 分词器与模型
# ==========================================
def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def default_lora_config(lora_dropout=0.05):
    return LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_policy_with_lora(device, lora_dropout=0.05):
    """基座 -> 合并 SFT 适配器 -> 挂一个新的可训练 LoRA。

    得到的模型同时扮演两个角色：
        policy    = SFT + LoRA（开启 adapter，可训练）
        reference = SFT（用 reference_mode() 临时关闭 adapter，不需要额外拷贝模型）

    PPO / GRPO 需要 rollout 时的 logprob 与更新时的 logprob 严格一致，
    因此这两个算法建议传 lora_dropout=0.0。
    """
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32
    ).to(device)
    sft_model = PeftModel.from_pretrained(base_model, SFT_ADAPTER_DIR)
    merged_model = sft_model.merge_and_unload()

    model = get_peft_model(merged_model, default_lora_config(lora_dropout))
    model.config.use_cache = False  # 训练时关闭；generate 时会显式打开
    model.print_trainable_parameters()
    return model


@contextlib.contextmanager
def reference_mode(model):
    """上下文内：关闭 LoRA（= SFT 参考策略）且不记录梯度。"""
    with torch.no_grad():
        with model.disable_adapter():
            yield


# ==========================================
# 3. 数据
# ==========================================
def format_prompt(text):
    """统一的 prompt 格式化入口。若 SFT 时用了 chat template，只需改这里。"""
    return text


def extract_prompt_chosen_rejected(example):
    """根据 opencsg/UltraFeedback-chinese 的实际结构提取 prompt, chosen, rejected。

    兼容两种格式：嵌套的 completions 列表 / 扁平字段。
    """
    if "completions" in example and isinstance(example["completions"], list):
        completions = example["completions"]
        sorted_comps = sorted(
            completions, key=lambda x: x.get("overall_score", 0), reverse=True
        )
        chosen_text = sorted_comps[0]["response"]
        rejected_text = sorted_comps[-1]["response"]
        prompt_text = example.get("instruction", sorted_comps[0].get("prompt", ""))
    else:
        prompt_text = example.get("prompt", example.get("instruction", ""))
        chosen_text = example.get("chosen_response", "")
        rejected_text = example.get("rejected_response", "")

    return {"prompt": prompt_text, "chosen": chosen_text, "rejected": rejected_text}


def _load_pairs():
    raw = load_dataset(
        "opencsg/UltraFeedback-chinese",
        split="train",
        data_files=config.DPO_DATASET_FILE,
    )
    print(raw[0])
    return raw.map(
        extract_prompt_chosen_rejected, remove_columns=raw.column_names
    ).filter(
        lambda x: x["prompt"]
        and x["chosen"]
        and x["rejected"]
        and x["chosen"] != x["rejected"]
    )


def load_preference_dataset(num_pairs):
    """DPO 用：返回含 prompt / chosen / rejected 的前 num_pairs 条数据。"""
    ds = _load_pairs()
    return ds.select(range(min(num_pairs, len(ds))))


def load_prompts(num_prompts, max_chars=400):
    """PPO / GRPO 用：只取 prompt（去重，过滤过长的），回答由当前策略自己采样。"""
    ds = _load_pairs()
    prompts, seen = [], set()
    for ex in ds:
        p = ex["prompt"]
        if p in seen or len(p) > max_chars:
            continue
        seen.add(p)
        prompts.append(p)
        if len(prompts) >= num_prompts:
            break
    return prompts


# ==========================================
# 4. 序列打包
# ==========================================
def build_prompt_completion_ids(
    tokenizer, prompt, completion, max_length=512, max_prompt_length=256
):
    """把文本转成 (prompt_ids, completion_ids)，completion 末尾补 EOS，总长截到 max_length。"""
    prompt_ids = tokenizer(format_prompt(prompt), add_special_tokens=False)["input_ids"]
    prompt_ids = prompt_ids[-max_prompt_length:]  # 过长时保留靠近回答的末尾
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    completion_ids = completion_ids + [tokenizer.eos_token_id]
    completion_ids = completion_ids[: max_length - len(prompt_ids)]
    return prompt_ids, completion_ids


def pack_sequences(pairs, pad_token_id, device=None):
    """把 [(prompt_ids, completion_ids), ...] 打包成 right-padding 的张量 batch。

    返回：
        input_ids      (N, T)
        attention_mask (N, T)
        loss_mask      (N, T)  只有 completion 位置为 1
    DPO / PPO / GRPO 全部使用这一个入口。
    """
    n = len(pairs)
    max_len = max(len(p) + len(c) for p, c in pairs)

    input_ids = torch.full((n, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((n, max_len), dtype=torch.long)
    loss_mask = torch.zeros((n, max_len), dtype=torch.float32)

    for i, (p, c) in enumerate(pairs):
        length = len(p) + len(c)
        input_ids[i, :length] = torch.tensor(p + c)
        attention_mask[i, :length] = 1
        loss_mask[i, len(p):length] = 1.0

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
    }
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


# ==========================================
# 5. 对数概率与掩码统计
# ==========================================
def logps_from_logits(logits, labels):
    """逐 token 的 log p(label)。-cross_entropy 比 log_softmax + gather 更省显存。

    logits: (N, T-1, V)   labels: (N, T-1)   返回 (N, T-1)
    """
    return -F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="none",
    ).view_as(labels)


def get_token_logps(model, input_ids, attention_mask):
    """逐 token 对数概率，位置 t 对应 token t+1 的概率，形状 (N, T-1)。"""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
    return logps_from_logits(logits, input_ids[:, 1:])


def sequence_logps(model, batch):
    """每条序列在 completion 部分的对数概率之和，形状 (N,)。"""
    token_logps = get_token_logps(model, batch["input_ids"], batch["attention_mask"])
    mask = batch["loss_mask"][:, 1:]
    return (token_logps * mask).sum(dim=-1)


def masked_mean(x, mask, dim=None):
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp(min=1.0)
    return (x * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1.0)


def masked_whiten(x, mask, eps=1e-8):
    """在掩码范围内做标准化（均值 0、方差 1）。"""
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + eps) * mask


# ==========================================
# 6. 采样（rollout）
# ==========================================
@torch.no_grad()
def generate_rollouts(
    model,
    tokenizer,
    prompts,
    num_samples=1,
    max_prompt_length=256,
    max_new_tokens=128,
    temperature=1.0,
    top_p=1.0,
):
    """对每个 prompt 采样 num_samples 条回复。

    返回 list[dict]，长度 len(prompts) * num_samples，同一 prompt 的样本相邻排列：
        prompt_ids / response_ids : 去掉 padding 的 token 列表（response 含 EOS）
        finished                  : 是否在长度上限之前自然结束
        prompt_index              : 对应 prompts 中的下标（GRPO 用它分组）
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    # 生成必须 left padding；用完立刻恢复
    old_pad, old_trunc = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "left", "left"
    enc = tokenizer(
        [format_prompt(p) for p in prompts],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_length,
        add_special_tokens=False,
    ).to(device)
    tokenizer.padding_side, tokenizer.truncation_side = old_pad, old_trunc

    gen = model.generate(
        **enc,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=0,                  # 关掉 top-k，否则采样分布 != 策略分布，on-policy 假设被破坏
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        num_return_sequences=num_samples,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

    p_len = enc["input_ids"].size(1)
    prompt_ids_all = enc["input_ids"].repeat_interleave(num_samples, dim=0)
    prompt_mask_all = enc["attention_mask"].repeat_interleave(num_samples, dim=0)
    responses = gen[:, p_len:]

    eos = tokenizer.eos_token_id
    rollouts = []
    for i in range(gen.size(0)):
        p_ids = prompt_ids_all[i][prompt_mask_all[i].bool()].tolist()
        r_ids = responses[i].tolist()
        finished = eos in r_ids
        if finished:
            r_ids = r_ids[: r_ids.index(eos) + 1]
        rollouts.append(
            {
                "prompt_ids": p_ids,
                "response_ids": r_ids,
                "finished": finished,
                "prompt_index": i // num_samples,
            }
        )

    if was_training:
        model.train()
    return rollouts


def decode_responses(tokenizer, rollouts):
    return [
        tokenizer.decode(r["response_ids"], skip_special_tokens=True) for r in rollouts
    ]


# ==========================================
# 7. 训练工具
# ==========================================
def build_optimizer(params, total_steps, lr=1e-5, weight_decay=0.0):
    """AdamW + 线性衰减（无 warmup），与 transformers.Trainer 默认行为一致。

    params 可以是参数列表，也可以是带各自 lr 的 param group 列表。
    """
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )
    return optimizer, scheduler


def optimizer_step(params, optimizer, scheduler, max_grad_norm=1.0):
    """梯度裁剪 -> 更新 -> 调度 -> 清梯度，返回裁剪前的梯度范数。"""
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return float(grad_norm)


class MetricLogger:
    """累积若干次的指标，flush 时返回平均值。"""

    def __init__(self):
        self.buf = defaultdict(list)

    def add(self, **kwargs):
        for k, v in kwargs.items():
            self.buf[k].append(float(v))

    def flush(self):
        avg = {k: sum(v) / len(v) for k, v in self.buf.items()}
        self.buf.clear()
        return avg

    @staticmethod
    def format(avg):
        return " | ".join(f"{k} {v:.4f}" for k, v in avg.items())
