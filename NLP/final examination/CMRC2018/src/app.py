import argparse
import numpy as np
import torch
import config
import gradio as gr
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


def load_qa_pipeline(model_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, device


def build_app(model_dir: str):
    tokenizer, model, device = load_qa_pipeline(model_dir)

    @torch.no_grad()
    def predict(context: str, question: str, max_answer_len: int = 30):
        if not context.strip() or not question.strip():
            return "请输入有效的篇章内容与问题。", "-", "-"

        encoded = tokenizer(
            question.strip(),
            context,
            truncation="only_second",
            max_length=384,
            stride=128,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )

        offset_mappings = encoded.pop("offset_mapping").cpu().numpy()
        encoded.pop("overflow_to_sample_mapping")

        model_inputs = {k: v.to(device) for k, v in encoded.items()}
        outputs = model(**model_inputs)

        start_logits_all = outputs.start_logits.cpu().numpy()
        end_logits_all = outputs.end_logits.cpu().numpy()

        best_score = -1e9
        best_answer = "未定位到明确答案"
        best_span = "-"

        for w_idx in range(start_logits_all.shape[0]):
            s_logits = start_logits_all[w_idx]
            e_logits = end_logits_all[w_idx]
            seq_ids = encoded.sequence_ids(w_idx)
            offsets = offset_mappings[w_idx]

            # 仅在 context (sequence_id == 1) 范围内搜索
            valid_indices = [idx for idx, sid in enumerate(seq_ids) if sid == 1 and offsets[idx][1] > offsets[idx][0]]
            if not valid_indices:
                continue

            s_probs = np.exp(s_logits - np.max(s_logits))
            s_probs = s_probs / np.sum(s_probs)
            e_probs = np.exp(e_logits - np.max(e_logits))
            e_probs = e_probs / np.sum(e_probs)

            for i in valid_indices:
                for j in valid_indices:
                    if j < i or (j - i + 1) > max_answer_len:
                        continue
                    joint_score = float(s_logits[i] + e_logits[j])
                    if joint_score > best_score:
                        c_start, c_end = int(offsets[i][0]), int(offsets[j][1])
                        if 0 <= c_start < c_end <= len(context):
                            best_score = joint_score
                            best_answer = context[c_start:c_end]
                            conf = float(s_probs[i] * e_probs[j])
                            best_span = f"字符索引 [{c_start}, {c_end}) | 跨度联合概率约 {conf:.4f}"

        return best_answer, best_span, f"{best_score:.2f}"

    examples = [
        [
            "《三国演义》是中国古典四大名著之一，由元末明初小说家罗贯中创作，描写了从东汉末年到西晋初年之间近百年的历史风云。",
            "《三国演义》的作者是谁？",
            30,
        ],
        [
            "港珠澳大桥跨越伶仃洋，东起香港特别行政区，西至广东省珠海市和澳门特别行政区，全长约55公里，是集桥、岛、隧于一体的世界级跨海集群工程。",
            "港珠澳大桥全长大约多少公里？",
            30,
        ],
    ]

    with gr.Blocks(title="CMRC2018 中文抽取式问答系统") as demo:
        gr.Markdown("## CMRC2018 中文抽取式问答系统（BERT / DistilBERT 微调）")
        with gr.Row():
            with gr.Column(scale=2):
                context_in = gr.Textbox(label="阅读篇章（Context）", lines=6, placeholder="粘贴中文段落...")
                question_in = gr.Textbox(label="问题（Question）", lines=2, placeholder="输入要查询的问题...")
                max_len_in = gr.Slider(minimum=5, maximum=64, value=30, step=1, label="最大答案长度（Token）")
                submit_btn = gr.Button("开始抽取", variant="primary")
            with gr.Column(scale=1):
                answer_out = gr.Textbox(label="预测答案", lines=2)
                span_out = gr.Textbox(label="原文字符跨度与置信度", lines=2)
                score_out = gr.Textbox(label="最高 Logit 联合得分", lines=1)

        gr.Examples(examples=examples, inputs=[context_in, question_in, max_len_in])
        submit_btn.click(fn=predict, inputs=[context_in, question_in, max_len_in], outputs=[answer_out, span_out, score_out])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="outputs/bert-base-chinese")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    app = build_app(args.model_dir)
    app.launch(share=args.share)
