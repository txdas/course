"""
PPO（Proximal Policy Optimization）用于 LLM 对齐 —— 纯 PyTorch 实现，复用 rl_common。

和 DPO 的核心区别：在线采样（策略自己生成回复）+ 奖励函数 + 价值网络（critic）。

一轮迭代：
  1. rollout   ：策略对一批 prompt 采样回复
  2. 打分      ：reward_fn 给每条回复一个标量分数
  3. 逐 token 奖励：  r_t = -β_kl · (log π(a_t) - log π_ref(a_t))，最后一个 token 再加上分数
  4. GAE       ：用价值网络估计 V_t，算优势 A_t 与回报 R_t
  5. 更新      ：同一批数据做若干 epoch 的小批量更新（裁剪的策略损失 + 价值损失）
"""
import rl_common as C  # 会先导入 config，务必放在最前面
import rewards as R

import math
from pathlib import Path

import torch
import torch.nn as nn

# --- 超参数 ---
NUM_PROMPTS = 256
ROLLOUT_BATCH = 8        # 每轮采样的 prompt 数（每个 prompt 1 条回复）
MINI_BATCH = 4           # PPO 更新的小批量大小
PPO_EPOCHS = 2           # 同一批 rollout 重复利用的轮数
MAX_PROMPT_LEN = 256
MAX_NEW_TOKENS = 128
TEMPERATURE = 1.0

GAMMA = 1.0              # 语言模型任务通常不折扣
LAM = 0.95               # GAE 的 λ
CLIP_EPS = 0.2           # 策略比率裁剪范围
VF_CLIP = None           # 价值裁剪范围；None 表示不裁剪（奖励尺度较大时 0.2 会让 critic 学得很慢）
VF_COEF = 0.5
KL_COEF = 0.05           # 逐 token KL 惩罚系数 β

LR = 1e-5                # LoRA 学习率
VALUE_LR = 1e-4          # 价值头是随机初始化的小模块，学习率可以大一些
MAX_GRAD_NORM = 1.0
LOGGING_EVERY = 1        # 每多少轮 rollout 打印一次
SEED = 42


class PolicyWithValueHead(nn.Module):
    """在 LM 骨干（含 LoRA）上加一个线性价值头；策略和 critic 共享骨干。"""

    def __init__(self, peft_model):
        super().__init__()
        self.model = peft_model
        self.v_head = nn.Linear(peft_model.config.hidden_size, 1)
        nn.init.zeros_(self.v_head.weight)  # 初始 V=0，避免一开始就把噪声梯度灌进骨干
        nn.init.zeros_(self.v_head.bias)

    def forward(self, input_ids, attention_mask):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # 位置 t 的隐藏状态 = “已看到 token 0..t、即将生成 token t+1”的状态 → V(s_t)
        hidden = out.hidden_states[-1][:, :-1]
        values = self.v_head(hidden).squeeze(-1)   # (N, T-1)
        logits = out.logits[:, :-1]                # (N, T-1, V)
        return logits, values


def compute_gae(token_rewards, values, mask, gamma, lam):
    """广义优势估计。所有张量形状 (N, T-1)，mask 为 1 表示 response token。

        δ_t = r_t + γ V_{t+1} - V_t
        A_t = δ_t + γ λ A_{t+1}
    序列终止后的 V 视为 0。
    """
    n, t_len = values.shape
    advantages = torch.zeros_like(values)
    last = torch.zeros(n, device=values.device)
    for t in reversed(range(t_len)):
        if t + 1 < t_len:
            next_v, next_m = values[:, t + 1], mask[:, t + 1]
        else:
            next_v = next_m = torch.zeros(n, device=values.device)
        delta = token_rewards[:, t] + gamma * next_v * next_m - values[:, t]
        last = delta + gamma * lam * next_m * last
        advantages[:, t] = last * mask[:, t]
    returns = advantages + values
    return advantages, returns


def main():
    C.set_seed(SEED)
    device = C.get_device()
    tokenizer = C.load_tokenizer()

    # PPO 要求采样时与更新时的 logprob 完全一致，所以 LoRA dropout 设为 0
    peft_model = C.load_policy_with_lora(device, lora_dropout=0.0)
    policy = PolicyWithValueHead(peft_model).to(device)
    reward_fn = R.build_reward_fn(device)

    prompts = C.load_prompts(NUM_PROMPTS)
    iters = len(prompts) // ROLLOUT_BATCH
    steps_per_iter = PPO_EPOCHS * math.ceil(ROLLOUT_BATCH / MINI_BATCH)
    total_steps = iters * steps_per_iter

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    v_params = list(policy.v_head.parameters())
    all_params = lora_params + v_params
    optimizer, scheduler = C.build_optimizer(
        [{"params": lora_params, "lr": LR}, {"params": v_params, "lr": VALUE_LR}],
        total_steps,
    )

    print(f"\n=== 开始 PPO 训练：{iters} 轮 rollout，共 {total_steps} 个优化步 ===")
    logger = C.MetricLogger()

    for it in range(iters):
        batch_prompts = prompts[it * ROLLOUT_BATCH : (it + 1) * ROLLOUT_BATCH]

        # ---------- 1. rollout ----------
        rollouts = C.generate_rollouts(
            peft_model, tokenizer, batch_prompts,
            num_samples=1,
            max_prompt_length=MAX_PROMPT_LEN,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )
        texts = C.decode_responses(tokenizer, rollouts)
        rep_prompts = [batch_prompts[r["prompt_index"]] for r in rollouts]
        finished = [r["finished"] for r in rollouts]

        # ---------- 2. 打分 ----------
        scores = reward_fn(rep_prompts, texts, finished).to(device)

        batch = C.pack_sequences(
            [(r["prompt_ids"], r["response_ids"]) for r in rollouts],
            tokenizer.pad_token_id,
            device=device,
        )
        ids, att = batch["input_ids"], batch["attention_mask"]
        mask = batch["loss_mask"][:, 1:]          # 与 logprob / value 对齐（长度 T-1）
        n, t_len = mask.shape

        # ---------- 3. 旧策略 / 参考策略 / 价值 ----------
        with torch.no_grad():
            logits, old_values = policy(ids, att)
            old_logps = C.logps_from_logits(logits, ids[:, 1:])
            del logits
            with C.reference_mode(peft_model):
                ref_logps = C.get_token_logps(peft_model, ids, att)

        # 逐 token 奖励 = KL 惩罚；分数加在每条回复的最后一个 token 上
        kl = (old_logps - ref_logps) * mask
        token_rewards = -KL_COEF * kl
        last_idx = (mask * torch.arange(t_len, device=device)).argmax(dim=-1)
        token_rewards[torch.arange(n, device=device), last_idx] += scores

        # ---------- 4. GAE ----------
        advantages, returns = compute_gae(token_rewards, old_values, mask, GAMMA, LAM)
        advantages = C.masked_whiten(advantages, mask)

        data = {
            "input_ids": ids,
            "attention_mask": att,
            "mask": mask,
            "old_logps": old_logps,
            "old_values": old_values,
            "advantages": advantages,
            "returns": returns,
        }

        # ---------- 5. PPO 更新 ----------
        policy.train()
        for _ in range(PPO_EPOCHS):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, MINI_BATCH):
                idx = perm[start : start + MINI_BATCH]
                mb = {k: v[idx] for k, v in data.items()}
                m = mb["mask"]

                logits, values = policy(mb["input_ids"], mb["attention_mask"])
                new_logps = C.logps_from_logits(logits, mb["input_ids"][:, 1:])
                del logits

                # 策略损失（PPO-Clip）
                ratio = torch.exp(new_logps - mb["old_logps"])
                adv = mb["advantages"]
                pg_loss = C.masked_mean(
                    torch.max(-adv * ratio,
                              -adv * torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)),
                    m,
                )

                # 价值损失
                vf_unclipped = (values - mb["returns"]) ** 2
                if VF_CLIP is not None:
                    v_clipped = mb["old_values"] + torch.clamp(
                        values - mb["old_values"], -VF_CLIP, VF_CLIP
                    )
                    vf_unclipped = torch.max(vf_unclipped, (v_clipped - mb["returns"]) ** 2)
                vf_loss = 0.5 * C.masked_mean(vf_unclipped, m)

                loss = pg_loss + VF_COEF * vf_loss
                loss.backward()
                grad_norm = C.optimizer_step(all_params, optimizer, scheduler, MAX_GRAD_NORM)

                with torch.no_grad():
                    logger.add(
                        pg_loss=pg_loss.item(),
                        vf_loss=vf_loss.item(),
                        approx_kl=C.masked_mean(mb["old_logps"] - new_logps, m).item(),
                        clipfrac=C.masked_mean(
                            ((ratio - 1).abs() > CLIP_EPS).float(), m
                        ).item(),
                        grad_norm=grad_norm,
                    )

        # ---------- 日志 ----------
        logger.add(
            score=scores.mean().item(),
            kl_ref=(kl.sum(-1) / mask.sum(-1).clamp(min=1)).mean().item(),
            resp_len=mask.sum(-1).float().mean().item(),
            finished=sum(finished) / len(finished),
        )
        if (it + 1) % LOGGING_EVERY == 0 or it + 1 == iters:
            print(f"iter {it + 1}/{iters} | " + C.MetricLogger.format(logger.flush()))

    # ---------- 保存 ----------
    peft_model.save_pretrained(C.PPO_ADAPTER_DIR)
    torch.save(policy.v_head.state_dict(), Path(C.PPO_ADAPTER_DIR) / "v_head.pt")
    print(f"PPO 对齐阶段完成，最终模型已保存至 {C.PPO_ADAPTER_DIR}！")


if __name__ == "__main__":
    main()
