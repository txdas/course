"""DPO（Direct Preference Optimization）—— 纯 PyTorch 实现，复用 rl_common。"""
import rl_common as C  # 会先导入 config，务必放在最前面

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# --- 超参数 ---
LEARNING_RATE = 1e-5
PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16
NUM_EPOCHS = 1
LOGGING_STEPS = 10
BETA = 0.1
MAX_LENGTH = 512
MAX_PROMPT_LENGTH = 256
MAX_GRAD_NORM = 1.0
NUM_PAIRS = 200
SEED = 42


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    """
    L = -log σ( β * [ (log π(yw|x) - log π_ref(yw|x)) - (log π(yl|x) - log π_ref(yl|x)) ] )
    """
    chosen_rewards = beta * (policy_chosen - ref_chosen)
    rejected_rewards = beta * (policy_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()


def main():
    C.set_seed(SEED)
    device = C.get_device()
    tokenizer = C.load_tokenizer()
    model = C.load_policy_with_lora(device, lora_dropout=0.05)

    # ---------- 数据 ----------
    print("\n=== 开始加载并处理 DPO 数据 (opencsg/UltraFeedback-chinese) ===")
    dataset = C.load_preference_dataset(NUM_PAIRS)

    def tokenize_example(ex):
        prompt_ids, chosen_ids = C.build_prompt_completion_ids(
            tokenizer, ex["prompt"], ex["chosen"], MAX_LENGTH, MAX_PROMPT_LENGTH
        )
        _, rejected_ids = C.build_prompt_completion_ids(
            tokenizer, ex["prompt"], ex["rejected"], MAX_LENGTH, MAX_PROMPT_LENGTH
        )
        return {
            "prompt_ids": prompt_ids,
            "chosen_ids": chosen_ids,
            "rejected_ids": rejected_ids,
        }

    tokenized = [tokenize_example(ex) for ex in dataset]
    tokenized = [t for t in tokenized if t["chosen_ids"] and t["rejected_ids"]]
    print(f"可用于训练的偏好对数量：{len(tokenized)}")

    def collate_fn(batch):
        # 前 B 条是 chosen，后 B 条是 rejected，一次前向同时算两者
        pairs = [(b["prompt_ids"], b["chosen_ids"]) for b in batch] + [
            (b["prompt_ids"], b["rejected_ids"]) for b in batch
        ]
        return C.pack_sequences(pairs, tokenizer.pad_token_id)

    generator = torch.Generator().manual_seed(SEED)
    dataloader = DataLoader(
        tokenized,
        batch_size=PER_DEVICE_BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
    )

    # ---------- 优化器 ----------
    params = [p for p in model.parameters() if p.requires_grad]
    n_micro = len(dataloader)
    total_steps = math.ceil(n_micro / GRAD_ACCUM_STEPS) * NUM_EPOCHS
    optimizer, scheduler = C.build_optimizer(params, total_steps, lr=LEARNING_RATE)

    # ---------- 训练 ----------
    print(f"\n=== 开始 DPO 训练：共 {total_steps} 个优化步 ===")
    model.train()
    logger = C.MetricLogger()
    global_step = 0

    for epoch in range(NUM_EPOCHS):
        for i, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            bsz = batch["input_ids"].size(0) // 2

            # 当前累积组的真实大小（最后一组可能不满 GRAD_ACCUM_STEPS）
            remaining = n_micro - (i // GRAD_ACCUM_STEPS) * GRAD_ACCUM_STEPS
            group_size = min(GRAD_ACCUM_STEPS, remaining)

            with C.reference_mode(model):               # 参考策略 = 关闭 LoRA 的 SFT 模型
                ref_logps = C.sequence_logps(model, batch)
            policy_logps = C.sequence_logps(model, batch)

            loss, chosen_r, rejected_r = dpo_loss(
                policy_logps[:bsz], policy_logps[bsz:],
                ref_logps[:bsz], ref_logps[bsz:],
                beta=BETA,
            )
            (loss / group_size).backward()

            logger.add(
                loss=loss.item(),
                reward_acc=(chosen_r > rejected_r).float().mean().item(),
                margin=(chosen_r - rejected_r).mean().item(),
                chosen_r=chosen_r.mean().item(),
                rejected_r=rejected_r.mean().item(),
            )

            if (i + 1) % GRAD_ACCUM_STEPS == 0 or (i + 1) == n_micro:
                grad_norm = C.optimizer_step(params, optimizer, scheduler, MAX_GRAD_NORM)
                global_step += 1
                if global_step % LOGGING_STEPS == 0 or global_step == total_steps:
                    avg = logger.flush()
                    avg["grad_norm"] = grad_norm
                    avg["lr"] = scheduler.get_last_lr()[0]
                    print(f"step {global_step}/{total_steps} | " + C.MetricLogger.format(avg))

    model.save_pretrained(C.DPO_ADAPTER_DIR)
    print(f"DPO 对齐阶段完成，最终模型已保存至 {C.DPO_ADAPTER_DIR}！")


if __name__ == "__main__":
    main()
