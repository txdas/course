# 必须先导入 config：它会设置 HF_HOME / HF_ENDPOINT，并定义默认保存目录
import config

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# 0. 基础配置与模型加载
# ==========================================
model_id = config.MODEL_ID
sft_adapter_dir = str(config.SFT_ADAPTER_DIR)  # ~/data/models/qwen2.5-0.5b/sft_final_adapter
dpo_adapter_dir = str(config.DPO_ADAPTER_DIR)  # ~/data/models/qwen2.5-0.5b/dpo_final_aligned_model

print("正在加载 Tokenizer 与基础模型...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)

# 1. 加载 SFT 模型 (Base + SFT LoRA)
print(f"正在加载 SFT 模型: {sft_adapter_dir}")
sft_model = PeftModel.from_pretrained(base_model, sft_adapter_dir)

# 2. 加载 DPO 对齐模型 (Base + DPO 最终权重)
print(f"正在加载 DPO 对齐模型: {dpo_adapter_dir}")
dpo_model = PeftModel.from_pretrained(base_model, dpo_adapter_dir)


# ==========================================
# 1. 定义推理与评估函数
# ==========================================
def generate_and_evaluate(model, prompt):
    formatted_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=384,
            temperature=0.3,  # 降低随机性，更稳定地对比文风
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response_only = full_response.replace(formatted_prompt, "").strip()

    # 统计字数与 Token 长度（用于量化冗余度）
    char_count = len(response_only)
    token_count = len(tokenizer.encode(response_only))

    return response_only, char_count, token_count


# ==========================================
# 2. 准备容易暴露冗余与套话的测试集
# ==========================================
evaluation_prompts = [
    "作为一个编程新手，我在学 Python 和 C++ 之间纠结，你建议先学哪个？请给出理由。",
    "为什么大语言模型在推理时会出现幻觉？请简要解释原因？",
    "如何看待当前人工智能技术对传统软件工程行业的冲击？",
]

print("\n" + "=" * 60)
print("开始进行 SFT 模型 vs DPO 对齐模型效果对比")
print("=" * 60 + "\n")

# ==========================================
# 3. 执行对比评测
# ==========================================
for i, prompt in enumerate(evaluation_prompts, 1):
    print(f"【测试题目 {i}】: {prompt}\n")

    # 评估 SFT 模型
    sft_ans, sft_chars, sft_tokens = generate_and_evaluate(sft_model, prompt)
    print(f"--- [1] SFT 模型输出 (字数: {sft_chars} | Token数: {sft_tokens}) ---")
    print(sft_ans)
    print("-" * 50)

    # 评估 DPO 模型
    dpo_ans, dpo_chars, dpo_tokens = generate_and_evaluate(dpo_model, prompt)
    print(f"--- [2] DPO 对齐模型输出 (字数: {dpo_chars} | Token数: {dpo_tokens}) ---")
    print(dpo_ans)
    print("=" * 60 + "\n")
