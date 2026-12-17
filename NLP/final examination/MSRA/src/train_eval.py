import argparse
import json
import os
import random
import time

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from data_loader import (
    decode_predictions_to_word_level,
    load_msra_dataset,
    tokenize_and_align_labels,
)
from labels import ID2LABEL, LABEL2ID, LABEL_LIST


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_lora_target_modules(model: torch.nn.Module, explicit_modules: str | None) -> list[str]:
    """推断模型中适合注入 LoRA 的注意力线性层名称。"""
    if explicit_modules:
        return [m.strip() for m in explicit_modules.split(",") if m.strip()]

    linear_leaf_names = {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    # BERT 系列常见命名
    if {"query", "value"}.issubset(linear_leaf_names):
        return ["query", "value"]
    # DistilBERT 系列常见命名
    if {"q_lin", "v_lin"}.issubset(linear_leaf_names):
        return ["q_lin", "v_lin"]
    # 回退：取所有非分类头的线性层名称
    candidates = sorted(n for n in linear_leaf_names if n != "classifier")
    return candidates or ["query", "value"]


def extract_entities(tokens: list[str], tags: list[str]) -> list[dict]:
    """从 BIO 标签序列中提取结构化实体列表，便于错误样例分析。"""
    entities = []
    start, current_type = None, None

    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if current_type is not None:
                entities.append({
                    "type": current_type,
                    "text": "".join(tokens[start:i]),
                    "start": start,
                    "end": i,
                })
            start = i
            current_type = tag[2:]
        elif tag.startswith("I-") and current_type == tag[2:]:
            continue
        else:
            if current_type is not None:
                entities.append({
                    "type": current_type,
                    "text": "".join(tokens[start:i]),
                    "start": start,
                    "end": i,
                })
                start, current_type = None, None

    if current_type is not None:
        entities.append({
            "type": current_type,
            "text": "".join(tokens[start:len(tokens)]),
            "start": start,
            "end": len(tokens),
        })
    return entities


@torch.no_grad()
def evaluate_entity_level(
    model,
    eval_features,
    raw_eval_examples,
    tokenizer,
    device,
    max_length=256,
    batch_size=32,
):
    model.eval()
    cols = ["input_ids", "attention_mask"]
    if "token_type_ids" in eval_features.column_names:
        cols.append("token_type_ids")

    loader = DataLoader(eval_features.select_columns(cols).with_format("torch"), batch_size=batch_size, shuffle=False)
    all_pred_ids = []

    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**inputs)
        pred_ids = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
        all_pred_ids.extend(pred_ids.tolist())

    true_seqs, pred_seqs = decode_predictions_to_word_level(
        all_pred_ids, raw_eval_examples, tokenizer, max_length=max_length
    )

    entity_precision = precision_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2) * 100
    entity_recall = recall_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2) * 100
    entity_f1 = f1_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2) * 100
    report_str = classification_report(true_seqs, pred_seqs, mode="strict", scheme=IOB2, digits=4)

    return {
        "precision": round(entity_precision, 2),
        "recall": round(entity_recall, 2),
        "f1": round(entity_f1, 2),
        "report": report_str,
        "true_seqs": true_seqs,
        "pred_seqs": pred_seqs,
    }


def save_model_artifact(model, tokenizer, output_dir: str, use_lora: bool, merge_lora: bool):
    """保存模型权重；若启用 LoRA 且 merge_lora=True，则合并权重后保存完整模型目录。"""
    if use_lora:
        adapter_dir = os.path.join(output_dir, "lora_adapter")
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(output_dir)
        if merge_lora:
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained(output_dir)
    else:
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--local_data_dir", type=str, default=None, help="本地 BIO 数据目录（包含 train.txt / test.txt）")
    parser.add_argument("--output_dir", type=str, default="outputs/bert-base-chinese")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    # LoRA 相关配置参数
    parser.add_argument("--use_lora", action="store_true", help="启用 LoRA 参数高效微调")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA 秩 r")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA 缩放因子 alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA Dropout 比例")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default=None,
        help="逗号分隔的目标线性层名称，如 query,value 或 q_lin,v_lin；不填则自动推断",
    )
    parser.add_argument(
        "--merge_lora",
        default=True,
        action="store_true",
        help="保存最优模型时将 LoRA 权重合并到基座权重中，便于 app.py 直接加载",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Info] Using device: {device} | Model: {args.model_name} | LoRA: {args.use_lora} | Seed: {args.seed}")

    train_raw, eval_raw = load_msra_dataset(
        local_dir=args.local_data_dir,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )
    print(f"[Info] Loaded samples -> train: {len(train_raw)}, eval: {len(eval_raw)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    trainable_info = {"mode": "full_finetuning"}
    if args.use_lora:
        target_modules = infer_lora_target_modules(model, args.lora_target_modules)
        lora_config = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            # 对 NER 分类头保持可训练，提高序列标注适配效果
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        trainable_info = {
            "mode": "lora",
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_ratio_pct": round(trainable_params / max(total_params, 1) * 100, 4),
        }

    model = model.to(device)

    train_features = train_raw.map(
        lambda x: tokenize_and_align_labels(x, tokenizer, args.max_length),
        batched=True,
        remove_columns=train_raw.column_names,
    )
    eval_features = eval_raw.map(
        lambda x: tokenize_and_align_labels(x, tokenizer, args.max_length),
        batched=True,
        remove_columns=eval_raw.column_names,
    )

    train_cols = ["input_ids", "attention_mask", "labels"]
    if "token_type_ids" in train_features.column_names:
        train_cols.append("token_type_ids")

    train_tensor_ds = train_features.select_columns(train_cols).with_format("torch")
    train_loader = DataLoader(
        train_tensor_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    history = []
    best_f1 = -1.0
    best_eval_pack = None
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / max(len(train_loader), 1)
        eval_res = evaluate_entity_level(
            model,
            eval_features,
            eval_raw,
            tokenizer,
            device,
            max_length=args.max_length,
            batch_size=args.batch_size * 2,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "entity_precision": eval_res["precision"],
            "entity_recall": eval_res["recall"],
            "entity_f1": eval_res["f1"],
        }
        history.append(epoch_record)
        print(
            f"[Epoch {epoch}] loss={avg_loss:.4f} | "
            f"Entity P={eval_res['precision']}% R={eval_res['recall']}% F1={eval_res['f1']}%"
        )

        if eval_res["f1"] > best_f1:
            best_f1 = eval_res["f1"]
            best_eval_pack = eval_res
            save_model_artifact(model, tokenizer, args.output_dir, args.use_lora, args.merge_lora)

    elapsed_sec = round(time.time() - start_time, 2)

    with open(os.path.join(args.output_dir, "seqeval_report.txt"), "w", encoding="utf-8") as f:
        f.write(best_eval_pack["report"])

    error_samples = []
    eval_tokens_list = eval_raw["tokens"]
    for i, tokens in enumerate(eval_tokens_list):
        g_tags = best_eval_pack["true_seqs"][i]
        p_tags = best_eval_pack["pred_seqs"][i]
        if g_tags != p_tags:
            error_samples.append({
                "index": i,
                "text": "".join(tokens),
                "gold_entities": extract_entities(tokens, g_tags),
                "pred_entities": extract_entities(tokens, p_tags),
                "gold_tags": g_tags,
                "pred_tags": p_tags,
            })

    summary = {
        "model_name": args.model_name,
        "local_data_dir": args.local_data_dir,
        "fine_tuning_config": trainable_info,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_length": args.max_length,
        "seed": args.seed,
        "elapsed_sec": elapsed_sec,
        "best_entity_f1": best_f1,
        "history": history,
        "error_sample_count": len(error_samples),
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "error_samples.json"), "w", encoding="utf-8") as f:
        json.dump(error_samples[:100], f, ensure_ascii=False, indent=2)

    print("\n=== Best seqeval Entity-Level Report ===")
    print(best_eval_pack["report"])


if __name__ == "__main__":
    main()
