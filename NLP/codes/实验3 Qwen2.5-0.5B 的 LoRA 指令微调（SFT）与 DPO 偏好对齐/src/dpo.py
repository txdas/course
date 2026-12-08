# 必须先导入 config：它会设置 HF_HOME / HF_ENDPOINT，并定义默认保存目录
import config

config.ensure_dirs()

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

# ==========================================
# 0. 基础配置与模型加载准备（适配 Mac MPS）
# ==========================================
model_id = config.MODEL_ID
sft_adapter_dir = str(config.SFT_ADAPTER_DIR)   # ~/data/models/qwen2.5-0.5b/sft_final_adapter
output_dir_dpo = str(config.DPO_OUTPUT_DIR)     # ~/data/models/qwen2.5-0.5b/dpo_ultrafeedback_zh_output
dpo_adapter_dir = str(config.DPO_ADAPTER_DIR)   # ~/data/models/qwen2.5-0.5b/dpo_final_aligned_model

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# LoRA 适配器配置
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ==========================================
# 阶段二：使用 opencsg/UltraFeedback-chinese 进行 200 对 DPO
# ==========================================
print("\n=== 开始加载并处理 DPO 数据 (opencsg/UltraFeedback-chinese) ===")

device = "mps" if torch.backends.mps.is_available() else "cpu"

base_model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float32
).to(device)

# 合并 SFT 适配器，使其成为 DPO 的参考策略
sft_model = PeftModel.from_pretrained(base_model, sft_adapter_dir)
merged_model = sft_model.merge_and_unload()

# 1. 加载原始的 UltraFeedback 中文数据集
raw_dpo_dataset = load_dataset(
    "opencsg/UltraFeedback-chinese",
    split="train",
    data_files=config.DPO_DATASET_FILE,
)


def extract_prompt_chosen_rejected(example):
    """根据 opencsg/UltraFeedback-chinese 的实际嵌套结构提取 prompt, chosen, rejected

    注：如果该数据集的列名是扁平的（例如直接有 prompt, chosen, rejected 字段），
    可以直接返回；如果是嵌套在 completions 里面，则在此处解析。
    """
    # 兼容处理：如果数据结构是嵌套的 completions 列表
    if "completions" in example and isinstance(example["completions"], list):
        completions = example["completions"]
        # 假设按 overall_score 排序，取最高和最低
        sorted_comps = sorted(
            completions, key=lambda x: x.get("overall_score", 0), reverse=True
        )
        chosen_text = sorted_comps[0]["response"]
        rejected_text = sorted_comps[-1]["response"]
        prompt_text = example.get(
            "instruction", sorted_comps[0].get("prompt", "")
        )
    else:
        # 如果已经是扁平的字段
        prompt_text = example.get("prompt", example.get("instruction", ""))
        chosen_text = example.get("chosen_response", "")
        rejected_text = example.get("rejected_response", "")

    return {"prompt": prompt_text, "chosen": chosen_text, "rejected": rejected_text}


# 2. 使用 .map 过滤并转换为标准 DPO 格式，同时去掉不匹配的复杂列
print(raw_dpo_dataset[0])

dpo_dataset = (
    raw_dpo_dataset.map(
        extract_prompt_chosen_rejected,
        remove_columns=raw_dpo_dataset.column_names,
    )
    .filter(
        lambda x: x["prompt"]
        and x["chosen"]
        and x["rejected"]
        and x["chosen"] != x["rejected"]
    )
    .select(range(200))
)

dpo_config = DPOConfig(
    output_dir=output_dir_dpo,
    learning_rate=1e-5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    num_train_epochs=1,
    logging_steps=10,
    beta=0.1,
    max_length=512,
    optim="adamw_torch",
)

dpo_trainer = DPOTrainer(
    model=merged_model,
    ref_model=None,
    args=dpo_config,
    train_dataset=dpo_dataset,
    processing_class=tokenizer,
    peft_config=peft_config,  # 合并后新建 LoRA，参考模型 = 关闭 adapter 的 SFT 模型
)

dpo_trainer.train()
dpo_trainer.model.save_pretrained(dpo_adapter_dir)
print(f"DPO 对齐阶段完成，最终模型已保存至 {dpo_adapter_dir}！")
