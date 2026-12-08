import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, CLIPVisionModel, CLIPImageProcessor
from peft import LoraConfig, get_peft_model

# ==========================================
# 0. 输出目录配置
#    只改变"训练产物"的保存位置,不触碰 HF_HOME / 模型与数据集的下载缓存
# ==========================================
MODEL_SAVE_DIR = os.path.expanduser("~/data/models/chinese_tiny_vlm_lora")

# ==========================================
# 1. 定义支持 PEFT 的微型多模态模型架构
# ==========================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device):
    # MPS/CPU 上直接用 fp32,最稳;只有支持 bf16 的 CUDA 才用 bf16
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32

class TinyVLMWithLoRA(nn.Module):
    def __init__(self, llm_id="Qwen/Qwen2.5-0.5B-Instruct",
                 clip_id="openai/clip-vit-base-patch32", device=None, dtype=None):
        super().__init__()
        self.device = device or get_device()
        self.dtype = dtype or get_dtype(self.device)
        print(f"设备: {self.device}, dtype: {self.dtype}")

        # 不再使用 device_map="auto",加载后统一 .to(device)
        self.vision_encoder = CLIPVisionModel.from_pretrained(
            clip_id, torch_dtype=self.dtype
        ).to(self.device)

        base_llm = AutoModelForCausalLM.from_pretrained(
            llm_id, torch_dtype=self.dtype
        ).to(self.device)          # 注意:必须在 get_peft_model 之前移动

        for p in self.vision_encoder.parameters():
            p.requires_grad = False

        peft_config = LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        self.llm = get_peft_model(base_llm, peft_config)
        self.llm.print_trainable_parameters()

        clip_hidden_size = self.vision_encoder.config.hidden_size
        llm_hidden_size = self.llm.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(clip_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        ).to(device=self.device, dtype=self.dtype)


    def forward(self, pixel_values, input_ids, attention_mask=None, labels=None):
        # 1. 提取图像 Patch 特征 -> 形状: [Batch, Num_Patches, 768]
        device = next(self.vision_encoder.parameters()).device
        pixel_values = pixel_values.to(device, dtype=self.vision_encoder.dtype)
        vision_outputs = self.vision_encoder(pixel_values=pixel_values)
        image_features = vision_outputs.last_hidden_state

        # 2. 通过投影层对齐 -> 形状: [Batch, Num_Patches, llm_hidden_size]
        projected_image_features = self.projector(image_features)

        # 3. 获取文本 Token 的 Embedding
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)

        # 4. 拼接多模态特征（图像特征前置）
        combined_embeds = torch.cat([projected_image_features, inputs_embeds], dim=1)

        # 5. 构造对应的 labels：图像部分不计算 Loss，设为 -100
        if labels is not None:
            batch_size, num_patches = projected_image_features.shape[0], projected_image_features.shape[1]
            ignore_labels = torch.full(
                (batch_size, num_patches),
                -100,
                dtype=labels.dtype,
                device=labels.device
            )
            combined_labels = torch.cat([ignore_labels, labels], dim=1)
        else:
            combined_labels = None

        # 6. 送入加载了 LoRA 的 LLM 计算交叉熵 Loss
        if attention_mask is not None:
                img_mask = torch.ones(
                    projected_image_features.shape[:2],
                    dtype=attention_mask.dtype, device=attention_mask.device
                )
                combined_mask = torch.cat([img_mask, attention_mask], dim=1)
        else:
            combined_mask = None
        outputs = self.llm(inputs_embeds=combined_embeds,
                            attention_mask=combined_mask,
                            labels=combined_labels)
        return outputs

    @torch.no_grad()
    def generate(self, pixel_values, input_ids, attention_mask=None, max_new_tokens=64, **gen_kwargs):
        """与 forward 同样的拼接方式:[图像patch embeds] + [prompt embeds],再交给 LLM 自回归生成"""

        v_device = next(self.vision_encoder.parameters()).device
        pixel_values = pixel_values.to(v_device, dtype=next(self.vision_encoder.parameters()).dtype)
        image_features = self.vision_encoder(pixel_values=pixel_values).last_hidden_state

        proj_dtype = next(self.projector.parameters()).dtype
        proj_device = next(self.projector.parameters()).device
        projected = self.projector(image_features.to(proj_device, dtype=proj_dtype))

        embed_layer = self.llm.get_input_embeddings()
        input_ids = input_ids.to(embed_layer.weight.device)
        text_embeds = embed_layer(input_ids)
        projected = projected.to(text_embeds.device, dtype=text_embeds.dtype)

        inputs_embeds = torch.cat([projected, text_embeds], dim=1)

        inputs_embeds = torch.cat([projected, text_embeds], dim=1)
        dev = inputs_embeds.device

        if attention_mask is None:
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long)
        attention_mask = attention_mask.to(dev)
        img_mask = torch.ones(projected.shape[:2], dtype=attention_mask.dtype, device=dev)
        full_mask = torch.cat([img_mask, attention_mask], dim=1)
        # 只传 inputs_embeds 时,generate 返回的是"新生成的 token"(不含 prompt)
        print("inputs_embeds:", inputs_embeds.device, "| mask:", full_mask.device,
              "| embed weight:", embed_layer.weight.device,
              "| inv_freq:", self.llm.base_model.model.model.rotary_emb.inv_freq.device)

        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            max_new_tokens=max_new_tokens,
            **gen_kwargs,
        )


# ==========================================
# 2. 数据集加载器 (复用前文的 LLaVA 中文子集)
# ==========================================
class ChineseLLaVADataset(Dataset):
    def __init__(self, hf_split_data, tokenizer, image_processor, max_length=256):
        self.data = hf_split_data
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # ---- 图像部分保持不变 ----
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
        pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

        # ---- 文本部分 ----
        user_text, gpt_text = "请描述这张图片。", "这是一张图片。"
        for turn in item.get("conversations", []):
            if turn.get("from") == "human":
                user_text = turn.get("value", "").replace("<image>", "").strip()
            elif turn.get("from") == "gpt":
                gpt_text = turn.get("value", "")

        tok = self.tokenizer
        prompt = f"User: {user_text}\nAssistant: "
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tok(gpt_text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]

        # 截断策略:prompt 最多占一半,保证回答部分一定有位置
        prompt_ids = prompt_ids[: self.max_length // 2]
        answer_ids = answer_ids[: self.max_length - len(prompt_ids)]

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids      # 只对回答算 loss
        attention_mask = [1] * len(input_ids)

        # 手动右侧 padding:pad 位置 label=-100,mask=0
        pad_len = self.max_length - len(input_ids)
        input_ids += [tok.pad_token_id] * pad_len
        labels += [-100] * pad_len
        attention_mask += [0] * pad_len

        return {
            "pixel_values": pixel_values,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# ==========================================
# 3. 主训练与联合优化循环
# ==========================================
def main():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    clip_id = "openai/clip-vit-base-patch32"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # tokenizer.pad_token = tokenizer.eos_token
    image_processor = CLIPImageProcessor.from_pretrained(clip_id)

    print("正在加载前 200 条中文多模态指令子集...")
    try:
        raw_dataset = load_dataset("LinkSoul/Chinese-LLaVA-Vision-Instructions", split="train[:200]")
    except Exception:
        raw_dataset = [{"conversations": [{"from": "human", "value": "这张图是什么？"}, {"from": "gpt", "value": "这是一张测试图片。"}]} for _ in range(200)]

    dataset = ChineseLLaVADataset(raw_dataset, tokenizer, image_processor)
    print(raw_dataset[0])
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 实例化带 LoRA 的多模态模型
    model = TinyVLMWithLoRA(llm_id=model_id, clip_id=clip_id)

    # 【关键修改】：将 Projector 的参数与 LLM 中注入的 LoRA 参数共同交给优化器
    optimizer = torch.optim.AdamW([
        {"params": model.projector.parameters(), "lr": 2e-4},
        {"params": [p for p in model.llm.parameters() if p.requires_grad], "lr": 1e-4},
    ])

    print("\n--- 开始联合微调 (Projector + LLM LoRA) ---")
    model.train()

    epochs = 2
    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(dataloader):
            pixel_values = batch["pixel_values"].to(model.device)
            input_ids = batch["input_ids"].to(model.device)
            labels = batch["labels"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            outputs = model(pixel_values=pixel_values, input_ids=input_ids,attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            if (step + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] | Step [{step+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")

        print(f"--> Epoch {epoch+1} 完成. 平均 Loss: {total_loss / len(dataloader):.4f}\n")

    # 保存训练好的 LoRA 权重与 Projector 权重
    # 保存到 ~/data/models/chinese_tiny_vlm_lora (HF_HOME 保持原样,仅影响输出目录)
    save_dir = MODEL_SAVE_DIR
    lora_dir = os.path.join(save_dir, "llm_lora")
    os.makedirs(lora_dir, exist_ok=True)
    model.llm.save_pretrained(lora_dir)
    torch.save(model.projector.state_dict(), os.path.join(save_dir, "projector.pt"))
    print(f"联合微调结束！权重已分别保存至 {save_dir}/")

if __name__ == "__main__":
    main()
