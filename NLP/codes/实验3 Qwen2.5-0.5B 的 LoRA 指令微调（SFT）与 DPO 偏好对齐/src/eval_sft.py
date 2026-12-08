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

print("正在加载 Tokenizer 与 Base 模型...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 加载原始 Base 模型（使用 bfloat16 适配 Mac/GPU）
base_model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)

# 加载 SFT 微调后的模型（Base + LoRA Adapter）
print(f"正在挂载 SFT 阶段训练好的 LoRA 权重: {sft_adapter_dir}")
sft_model = PeftModel.from_pretrained(base_model, sft_adapter_dir)


# ==========================================
# 1. 定义推理测试函数
# ==========================================
def generate_response(model, prompt, max_new_tokens=256):
    # 推荐采用与训练时一致的提示词结构
    formatted_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 解码并截断掉输入的 prompt 部分
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response_only = full_response.replace(formatted_prompt, "").strip()
    return response_only


# ==========================================
# 2. 准备评测测试集（多样化中文指令）
# ==========================================
test_prompts = [
    "请用Python写一个快速排序算法。",
    "为什么大语言模型在推理时会出现幻觉？请简要解释原因。",
    "将以下句子改写得更有诗意：今天天气很好，阳光洒在草地上。",
    "请列举3个健康的生活习惯，并说明理由。",
]

print("\n" + "=" * 50)
print("开始进行 SFT 训练前后效果对比评测")
print("=" * 50 + "\n")

# ==========================================
# 3. 执行对比评测
# ==========================================
for i, prompt in enumerate(test_prompts, 1):
    print(f"【测试题目 {i}】: {prompt}\n")

    # 1. 评估 Base 模型
    print("--- 1. 原始 Base 模型输出 ---")
    base_ans = generate_response(base_model, prompt)
    print(base_ans if base_ans else "[模型输出了空文本或仅续写了无关内容]")
    print("-" * 40)

    # 2. 评估 SFT 模型
    print("--- 2. SFT 微调后模型输出 ---")
    sft_ans = generate_response(sft_model, prompt)
    print(sft_ans)
    print("=" * 50 + "\n")
