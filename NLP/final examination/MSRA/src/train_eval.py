import argparse
import json
import os
import random
import time

import numpy as np
import torch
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

    eval_tensor_ds = eval_features.select_columns(cols).with_format("torch")
    loader = DataLoader(eval_tensor_ds, batch_size=batch_size, shuffle=False)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--local_data_dir", type=str, default=None, help="本地 BIO 数据目录（包含 train.txt / test.txt）")
    parser.add_argument("--output_dir", type=str, default="outputs/bert-base-chinese")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device: {device} | Model: {args.model_name} | Seed: {args.seed}")

    # [修改点 1] 透传 local_data_dir，兼容本地 BIO 文件、Parquet 与网络回退下载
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
    ).to(device)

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
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)

    elapsed_sec = round(time.time() - start_time, 2)

    with open(os.path.join(args.output_dir, "seqeval_report.txt"), "w", encoding="utf-8") as f:
        f.write(best_eval_pack["report"])

    # [修改点 2] 稳健遍历 eval_raw["tokens"] 导出错误样例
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
