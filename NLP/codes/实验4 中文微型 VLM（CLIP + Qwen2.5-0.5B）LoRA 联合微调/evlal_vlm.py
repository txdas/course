import os
import torch
from PIL import Image
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from datasets import load_dataset
from transformers import AutoTokenizer,  CLIPImageProcessor
from vlm_sft import TinyVLMWithLoRA, ChineseLLaVADataset, MODEL_SAVE_DIR

# 训练产物默认位置:~/data/models/chinese_tiny_vlm_lora(与 vlm_sft.py 保持一致)
DEFAULT_CKPT_DIR = MODEL_SAVE_DIR



def load_trained_weights(model, ckpt_dir=DEFAULT_CKPT_DIR):
    """把训练保存的 LoRA 权重和 projector 权重加载进已构建好的 TinyVLMWithLoRA"""
    # ---- 1) LoRA 权重 ----
    lora_dir = os.path.join(ckpt_dir, "llm_lora")
    st_path = os.path.join(lora_dir, "adapter_model.safetensors")
    bin_path = os.path.join(lora_dir, "adapter_model.bin")
    if os.path.exists(st_path):
        lora_state = load_file(st_path)
    elif os.path.exists(bin_path):
        lora_state = torch.load(bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"在 {lora_dir} 下没有找到 adapter 权重文件")

    # 加载前后对比 LoRA-B 的绝对值和,确认确实载入了(B 初始为 0)
    def lora_b_abs_sum():
        return sum(p.detach().abs().float().sum().item()
                   for n, p in model.llm.named_parameters() if "lora_B" in n)

    before_sum = lora_b_abs_sum()
    result = set_peft_model_state_dict(model.llm, lora_state)
    after_sum = lora_b_abs_sum()
    unexpected = getattr(result, "unexpected_keys", [])
    print(f"[LoRA] lora_B 绝对值和: {before_sum:.4f} -> {after_sum:.4f}"
          f"{'  (警告: 加载前后没变化,可能没加载成功)' if after_sum == before_sum else ''}")
    if unexpected:
        print(f"[LoRA] 有 {len(unexpected)} 个 unexpected keys, 例如: {unexpected[:3]}")

    # ---- 2) Projector 权重 ----
    proj_path = os.path.join(ckpt_dir, "projector.pt")
    proj_state = torch.load(proj_path, map_location="cpu")
    model.projector.load_state_dict(proj_state)   # load_state_dict 会自动转成当前参数的 dtype/device
    print(f"[Projector] 已从 {proj_path} 加载")
    return model


def parse_item(item):
    """与 Dataset 中一致的解析逻辑,返回 (image, user_text, gpt_text)"""
    image_input = item.get("image", None)
    try:
        if isinstance(image_input, str):
            image = Image.open(image_input).convert("RGB")
        elif hasattr(image_input, "convert"):
            image = image_input.convert("RGB")
        else:
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))
    except Exception:
        image = Image.new("RGB", (224, 224), color=(128, 128, 128))

    user_text, gpt_text = "请描述这张图片。", "这是一张图片。"
    for turn in item.get("conversations", []):
        if turn.get("from") == "human":
            user_text = turn.get("value", "").replace("<image>", "").strip()
        elif turn.get("from") == "gpt":
            gpt_text = turn.get("value", "")
    return image, user_text, gpt_text


@torch.no_grad()
def evaluate_samples(model, raw_dataset, dataset, tokenizer, image_processor,
                     indices=(0, 1, 2), max_new_tokens=64):
    """对固定的训练样本做贪心生成 + teacher-forcing loss,返回结果列表"""
    was_training = model.training
    model.eval()
    device = model.llm.device
    results = []


    for idx in indices:
        image, user_text, gpt_text = parse_item(raw_dataset[idx])
        pixel_values = image_processor(images=image, return_tensors="pt")["pixel_values"]

        # 1) 生成:prompt 格式必须与训练时完全一致
        prompt = f"User: {user_text}\nAssistant: "
        enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        out_ids = model.generate(
            pixel_values=pixel_values,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,                    # 贪心,保证前后可比
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

        # 2) 同一条样本的 teacher-forcing loss(与训练口径一致)
        sample = dataset[idx]
        batch = {k: v.unsqueeze(0).to(device) for k, v in sample.items()}
        loss = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        ).loss.item()

        results.append({"idx": idx, "question": user_text, "reference": gpt_text,
                        "prediction": pred, "loss": loss})

    if was_training:
        model.train()
    return results


def print_comparison(before, after, max_chars=200):
    cut = lambda s: s if len(s) <= max_chars else s[:max_chars] + "..."
    for b, a in zip(before, after):
        print("=" * 80)
        print(f"[样本 {b['idx']}]")
        print(f"问题    : {cut(b['question'])}")
        print(f"标准答案: {cut(b['reference'])}")
        print(f"训练前  : {cut(b['prediction'])}   (loss={b['loss']:.4f})")
        print(f"训练后  : {cut(a['prediction'])}   (loss={a['loss']:.4f})")
    print("=" * 80)
    print(f"平均 loss: 训练前 {sum(r['loss'] for r in before)/len(before):.4f} "
          f"-> 训练后 {sum(r['loss'] for r in after)/len(after):.4f}")

def evaluate_with_checkpoint(
    ckpt_dir=DEFAULT_CKPT_DIR,
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    clip_id="openai/clip-vit-base-patch32",
    eval_indices=(0, 1, 2),          # 训练集内的 3 条
    heldout_range=None,              # 例如 (200, 203): 额外评估未参与训练的样本
    max_length=256,                  # 必须与训练时 Dataset 的 max_length 一致
    max_new_tokens=64,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    image_processor = CLIPImageProcessor.from_pretrained(clip_id)

    # ---- 数据:与训练时相同的切片,保证 eval_indices 指向同样的训练样本 ----
    raw_train = load_dataset("LinkSoul/Chinese-LLaVA-Vision-Instructions", split="train[:200]")
    train_ds = ChineseLLaVADataset(raw_train, tokenizer, image_processor, max_length=max_length)

    # ---- 构建模型(结构必须与训练时一致:同样的 LoRA 配置、同样的 dtype 设置)----
    torch.manual_seed(0)  # 让"训练前"的随机 projector 可复现
    model = TinyVLMWithLoRA(llm_id=model_id, clip_id=clip_id)
    model.eval()

    # ---- 训练前:LoRA-B=0 + 随机 projector ----
    print("\n>>> 评估:训练前(未加载权重)")
    before = evaluate_samples(model, raw_train, train_ds, tokenizer, image_processor,
                              eval_indices, max_new_tokens)

    # ---- 加载训练好的权重 ----
    print("\n>>> 加载训练好的权重")
    load_trained_weights(model, ckpt_dir)
    model.eval()

    # ---- 训练后 ----
    print("\n>>> 评估:训练后(已加载权重)—— 训练集样本")
    after = evaluate_samples(model, raw_train, train_ds, tokenizer, image_processor,
                             eval_indices, max_new_tokens)
    print_comparison(before, after)

    # ---- 可选:未参与训练的样本(检验泛化,而不只是记忆)----
    if heldout_range is not None:
        lo, hi = heldout_range
        raw_held = load_dataset("LinkSoul/Chinese-LLaVA-Vision-Instructions",
                                split=f"train[{lo}:{hi}]")
        held_ds = ChineseLLaVADataset(raw_held, tokenizer, image_processor, max_length=max_length)
        held_idx = tuple(range(len(raw_held)))

        # 训练后的结果
        print("\n>>> 评估:训练后 —— 未参与训练的样本")
        held_after = evaluate_samples(model, raw_held, held_ds, tokenizer, image_processor,
                                      held_idx, max_new_tokens)

        # 训练前的结果:临时把 LoRA 关掉,projector 仍是训练后的,仅作参考
        with model.llm.disable_adapter():
            held_base = evaluate_samples(model, raw_held, held_ds, tokenizer, image_processor,
                                         held_idx, max_new_tokens)
        print("\n[参考] 左: 关闭 LoRA(仍用训练后的 projector) / 右: 完整训练后模型")
        print_comparison(held_base, held_after)

    return before, after


if __name__ == "__main__":
    evaluate_with_checkpoint(heldout_range=(200, 203))
