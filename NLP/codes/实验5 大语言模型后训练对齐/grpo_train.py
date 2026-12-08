"""
GRPO（Group Relative Policy Optimization）—— 纯 PyTorch 实现，复用 rl_common。

和 PPO 的区别：不需要价值网络（critic）。
  对同一个 prompt 采样 G 条回复，用组内奖励的相对高低作为优势：
        A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
  同一条回复的所有 token 共享同一个优势；KL 约束不再放进奖励，而是直接加在损失里（k3 估计）：
        KL_t = exp(ref - logp) - (ref - logp) - 1
  损失： L = -min(ratio·A, clip(ratio)·A) + β · KL_t
"""
import rl_common as C  # 会先导入 config，务必放在最前面
import rewards as R

import torch

# --- 超参数 ---
NUM_PROMPTS = 128
PROMPTS_PER_STEP = 2      # 每个优化步使用的 prompt 数
GROUP_SIZE = 4            # 每个 prompt 采样的回复数 G
MICRO_BATCH = 4           # 前向/反向的小批量（显存不够就调小）
INNER_EPOCHS = 1          # 同一批 rollout 的更新次数 μ（=1 时严格 on-policy）
MAX_PROMPT_LEN = 256
MAX_NEW_TOKENS = 128
TEMPERATURE = 1.0

CLIP_EPS = 0.2
KL_COEF = 0.04            # β
LOSS_AGG = "seq_mean"     # "seq_mean": 先对每条回复按 token 平均再对回复平均（原版 GRPO）
                          # "token_mean": 所有 token 一起平均（DAPO 风格，长回复权重更大）
LR = 1e-5
MAX_GRAD_NORM = 1.0
LOGGING_EVERY = 1
SEED = 42


def group_advantages(scores, group_size, eps=1e-4):
    """scores: (B*G,)，同一 prompt 的 G 条相邻。返回形状 (B*G,) 的组内标准化优势。"""
    grouped = scores.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True)
    return ((grouped - mean) / (std + eps)).view(-1), std.mean().item()


def grpo_loss(new_logps, old_logps, ref_logps, advantages, mask):
    """逐 token 的 GRPO 损失，返回标量及若干监控指标。"""
    ratio = torch.exp(new_logps - old_logps)
    adv = advantages.unsqueeze(-1)                       # (N,1) 广播到每个 token
    surrogate = torch.min(ratio * adv, torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv)

    diff = ref_logps - new_logps
    kl = torch.exp(diff) - diff - 1                      # k3 估计，恒 ≥ 0

    per_token = -(surrogate - KL_COEF * kl)
    if LOSS_AGG == "seq_mean":
        loss = C.masked_mean(per_token, mask, dim=-1).mean()
    else:
        loss = C.masked_mean(per_token, mask)

    with torch.no_grad():
        kl_mean = C.masked_mean(kl, mask).item()
        clipfrac = C.masked_mean(((ratio - 1).abs() > CLIP_EPS).float(), mask).item()
    return loss, kl_mean, clipfrac


def main():
    C.set_seed(SEED)
    device = C.get_device()
    tokenizer = C.load_tokenizer()

    # rollout 与更新的 logprob 需一致，LoRA dropout 设为 0
    model = C.load_policy_with_lora(device, lora_dropout=0.0)
    reward_fn = R.build_reward_fn(device)

    prompts = C.load_prompts(NUM_PROMPTS)
    iters = len(prompts) // PROMPTS_PER_STEP
    total_steps = iters * INNER_EPOCHS

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer, scheduler = C.build_optimizer(params, total_steps, lr=LR)

    print(f"\n=== 开始 GRPO 训练：{iters} 轮 rollout，共 {total_steps} 个优化步 ===")
    logger = C.MetricLogger()

    for it in range(iters):
        batch_prompts = prompts[it * PROMPTS_PER_STEP : (it + 1) * PROMPTS_PER_STEP]

        # ---------- 1. 每个 prompt 采样 G 条回复 ----------
        rollouts = C.generate_rollouts(
            model, tokenizer, batch_prompts,
            num_samples=GROUP_SIZE,
            max_prompt_length=MAX_PROMPT_LEN,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )
        texts = C.decode_responses(tokenizer, rollouts)
        rep_prompts = [batch_prompts[r["prompt_index"]] for r in rollouts]
        finished = [r["finished"] for r in rollouts]

        # ---------- 2. 奖励 -> 组内相对优势 ----------
        scores = reward_fn(rep_prompts, texts, finished).to(device)
        advantages, group_std = group_advantages(scores, GROUP_SIZE)

        batch = C.pack_sequences(
            [(r["prompt_ids"], r["response_ids"]) for r in rollouts],
            tokenizer.pad_token_id,
            device=device,
        )
        ids, att = batch["input_ids"], batch["attention_mask"]
        mask = batch["loss_mask"][:, 1:]
        n = ids.size(0)

        # ---------- 3. 旧策略 / 参考策略的 logprob（不需要梯度） ----------
        with torch.no_grad():
            old_logps = C.get_token_logps(model, ids, att)
        with C.reference_mode(model):
            ref_logps = C.get_token_logps(model, ids, att)

        # ---------- 4. 更新 ----------
        model.train()
        for _ in range(INNER_EPOCHS):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, MICRO_BATCH):
                idx = perm[start : start + MICRO_BATCH]
                new_logps = C.get_token_logps(model, ids[idx], att[idx])
                loss, kl_mean, clipfrac = grpo_loss(
                    new_logps, old_logps[idx], ref_logps[idx], advantages[idx], mask[idx]
                )
                (loss * len(idx) / n).backward()   # 梯度累积：按小批量占比加权
                logger.add(loss=loss.item(), kl=kl_mean, clipfrac=clipfrac)
            grad_norm = C.optimizer_step(params, optimizer, scheduler, MAX_GRAD_NORM)
            logger.add(grad_norm=grad_norm)

        # ---------- 日志 ----------
        logger.add(
            reward=scores.mean().item(),
            group_std=group_std,
            resp_len=mask.sum(-1).float().mean().item(),
            finished=sum(finished) / len(finished),
        )
        if (it + 1) % LOGGING_EVERY == 0 or it + 1 == iters:
            print(f"iter {it + 1}/{iters} | " + C.MetricLogger.format(logger.flush()))

    model.save_pretrained(C.GRPO_ADAPTER_DIR)
    print(f"GRPO 对齐阶段完成，最终模型已保存至 {C.GRPO_ADAPTER_DIR}！")


if __name__ == "__main__":
    main()
