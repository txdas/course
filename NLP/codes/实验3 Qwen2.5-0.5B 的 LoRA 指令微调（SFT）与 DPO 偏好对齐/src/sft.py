# 必须先导入 config：它会设置 HF_HOME / HF_ENDPOINT，并定义默认保存目录
import config

config.ensure_dirs()

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

if torch.backends.mps.is_available():
    torch.mps.empty_cache()

# ==========================================
# 0. 基础配置与模型加载准备（默认保存目录见 config.py）
# ==========================================
model_id = config.MODEL_ID  # 可替换为 Qwen/Qwen2.5-7B 或 Llama-3.2-1.5B 等
output_dir_sft = str(config.SFT_OUTPUT_DIR)      # ~/data/models/qwen2.5-0.5b/sft_alpaca_zh_output
sft_adapter_dir = str(config.SFT_ADAPTER_DIR)    # ~/data/models/qwen2.5-0.5b/sft_final_adapter

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Mac 上训练 1.5B 模型直接用 bfloat16 加载即可，无需 bitsandbytes 4-bit 量化
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",  # 自动识别 mps
    trust_remote_code=True,
)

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
# 阶段一：使用 shibing624/alpaca-zh 进行 100 条 SFT
# ==========================================
print("=== 开始加载并处理 SFT 数据 (shibing624/alpaca-zh) ===")

sft_dataset = load_dataset("shibing624/alpaca-zh", split="train").select(
    range(100)
)


# 新版 TRL 推荐直接将数据集映射为包含 "text" 字段的格式
def format_sft_example(example):
    instruction = example["instruction"]
    input_text = example.get("input", "")
    output = example["output"]

    if input_text and len(input_text.strip()) > 0:
        prompt = f"### 指令:\n{instruction}\n\n### 输入:\n{input_text}\n\n### 回答:\n"
    else:
        prompt = f"### 指令:\n{instruction}\n\n### 回答:\n"

    return {"text": prompt + output + tokenizer.eos_token}


sft_dataset = sft_dataset.map(format_sft_example)

sft_config = SFTConfig(
    output_dir=output_dir_sft,
    per_device_train_batch_size=1,  # Mac 统一内存建议设小一点，配合梯度累积
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    logging_steps=10,
    num_train_epochs=3,
    max_length=1024,  # 新版 trl 中参数名为 max_length 且放在 SFTConfig 中
    dataset_text_field="text",  # 指定文本列名
    bf16=True,
    optim="adamw_torch",  # Mac 不支持 paged_adamw_8bit，改用原生 adamw_torch
)

sft_trainer = SFTTrainer(
    model=model,
    train_dataset=sft_dataset,
    peft_config=peft_config,
    args=sft_config,
    processing_class=tokenizer,  # 新版 trl 推荐用 processing_class 替代 tokenizer
)

sft_trainer.train()
sft_trainer.model.save_pretrained(sft_adapter_dir)
print(f"SFT 阶段完成，Adapter 已保存至 {sft_adapter_dir}")
