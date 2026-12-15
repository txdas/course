import argparse
import json
import os
import random
import time
from collections import defaultdict
import config

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

from metrics import evaluate_predictions
from preprocess import prepare_train_features, prepare_validation_features


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def postprocess_qa_predictions(
    examples,
    features,
    all_start_logits: np.ndarray,
    all_end_logits: np.ndarray,
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> dict[str, str]:
    features_per_example = defaultdict(list)
    for idx, ex_id in enumerate(features["example_id"]):
        features_per_example[ex_id].append(idx)

    predictions = {}
    for ex in examples:
        ex_id = ex["id"]
        context = ex["context"]
        feature_indices = features_per_example[ex_id]

        best_score = -1e9
        best_answer = ""

        for feat_idx in feature_indices:
            start_logits = all_start_logits[feat_idx]
            end_logits = all_end_logits[feat_idx]
            offsets = features["offset_mapping"][feat_idx]

            start_indexes = np.argsort(start_logits)[-n_best_size:][::-1]
            end_indexes = np.argsort(end_logits)[-n_best_size:][::-1]

            for s_idx in start_indexes:
                for e_idx in end_indexes:
                    if s_idx >= len(offsets) or e_idx >= len(offsets):
                        continue
                    if offsets[s_idx] is None or offsets[e_idx] is None:
                        continue
                    if e_idx < s_idx or (e_idx - s_idx + 1) > max_answer_length:
                        continue

                    score = float(start_logits[s_idx] + end_logits[e_idx])
                    if score > best_score:
                        start_char = offsets[s_idx][0]
                        end_char = offsets[e_idx][1]
                        if 0 <= start_char < end_char <= len(context):
                            best_score = score
                            best_answer = context[start_char:end_char]

        predictions[ex_id] = best_answer

    return predictions


@torch.no_grad()
def evaluate(model, val_features, raw_val_examples, device, batch_size=32):
    model.eval()
    eval_cols = ["input_ids", "attention_mask"]
    if "token_type_ids" in val_features.column_names:
        eval_cols.append("token_type_ids")

    eval_dataset = val_features.select_columns(eval_cols).with_format("torch")
    loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    start_logits_list, end_logits_list = [], []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        outputs = model(**inputs)
        start_logits_list.append(outputs.start_logits.cpu().numpy())
        end_logits_list.append(outputs.end_logits.cpu().numpy())

    all_start_logits = np.concatenate(start_logits_list, axis=0)
    all_end_logits = np.concatenate(end_logits_list, axis=0)

    preds = postprocess_qa_predictions(raw_val_examples, val_features, all_start_logits, all_end_logits)
    refs = {ex["id"]: ex["answers"]["text"] for ex in raw_val_examples}
    metrics = evaluate_predictions(preds, refs)
    return metrics, preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-chinese")
    parser.add_argument("--output_dir", type=str, default="outputs/bert-base-chinese")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--doc_stride", type=int, default=128)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    # 加载 CMRC2018（若本地有 json 也可改为 load_dataset("json", data_files=...)）
    dataset = load_dataset("hfl/cmrc2018")
    train_raw = dataset["train"]
    val_raw = dataset["validation"]

    if args.max_train_samples:
        train_raw = train_raw.select(range(min(args.max_train_samples, len(train_raw))))
    if args.max_val_samples:
        val_raw = val_raw.select(range(min(args.max_val_samples, len(val_raw))))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name).to(device)

    train_features = train_raw.map(
        lambda x: prepare_train_features(x, tokenizer, args.max_length, args.doc_stride),
        batched=True,
        remove_columns=train_raw.column_names,
    )
    val_features = val_raw.map(
        lambda x: prepare_validation_features(x, tokenizer, args.max_length, args.doc_stride),
        batched=True,
        remove_columns=val_raw.column_names,
    )

    train_cols = ["input_ids", "attention_mask", "start_positions", "end_positions"]
    if "token_type_ids" in train_features.column_names:
        train_cols.append("token_type_ids")

    train_dataset = train_features.select_columns(train_cols).with_format("torch")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    history = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(len(train_loader), 1)
        val_metrics, preds = evaluate(model, val_features, val_raw, device, batch_size=args.batch_size * 2)
        record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_em": val_metrics["em"],
            "val_f1": val_metrics["f1"],
        }
        history.append(record)
        print(f"[Epoch {epoch}] loss={avg_loss:.4f} | EM={val_metrics['em']} | F1={val_metrics['f1']}")

    elapsed_sec = round(time.time() - start_time, 2)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 保存错误样例便于报告分析
    error_cases = []
    for ex in val_raw:
        qid = ex["id"]
        pred = preds.get(qid, "")
        golds = ex["answers"]["text"]
        if all(pred.strip() != g.strip() for g in golds):
            error_cases.append({
                "id": qid,
                "question": ex["question"],
                "gold_answers": golds,
                "pred_answer": pred,
                "context_preview": ex["context"][:200],
            })

    summary = {
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "elapsed_sec": elapsed_sec,
        "history": history,
        "final_metrics": history[-1],
        "error_count": len(error_cases),
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "error_cases.json"), "w", encoding="utf-8") as f:
        json.dump(error_cases[:50], f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
