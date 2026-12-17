import argparse
import torch
import config
import gradio as gr
from transformers import AutoModelForTokenClassification, AutoTokenizer
from labels import ID2LABEL
from train_eval import extract_entities


TYPE_CN = {
    "PER": "人名 (PER)",
    "LOC": "地名 (LOC)",
    "ORG": "机构名 (ORG)",
}


def build_demo(model_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
    model.eval()

    @torch.no_grad()
    def predict_ner(text: str):
        text = text.strip()
        if not text:
            return [], []

        chars = list(text)
        encoded = tokenizer(
            chars,
            is_split_into_words=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        word_ids = encoded.word_ids(batch_index=0)
        model_inputs = {k: v.to(device) for k, v in encoded.items()}
        outputs = model(**model_inputs)
        pred_ids = torch.argmax(outputs.logits, dim=-1)[0].cpu().numpy()

        word_to_tag = {}
        for tok_idx, w_idx in enumerate(word_ids):
            if w_idx is not None and w_idx < len(chars) and w_idx not in word_to_tag:
                word_to_tag[w_idx] = ID2LABEL[int(pred_ids[tok_idx])]

        pred_tags = [word_to_tag.get(i, "O") for i in range(len(chars))]
        entities = extract_entities(chars, pred_tags)

        # 构造 Gradio HighlightedText 所需元组列表 [(片段, 类别标签), ...]
        highlighted = []
        cursor = 0
        for ent in entities:
            if ent["start"] > cursor:
                highlighted.append((text[cursor:ent["start"]], None))
            highlighted.append((text[ent["start"]:ent["end"]], TYPE_CN.get(ent["type"], ent["type"])))
            cursor = ent["end"]
        if cursor < len(text):
            highlighted.append((text[cursor:], None))

        table_rows = [
            [ent["text"], TYPE_CN.get(ent["type"], ent["type"]), ent["start"], ent["end"]]
            for ent in entities
        ]
        return highlighted, table_rows

    examples = [
        ["张明在北京市海淀区清华大学参加了由中国科学院计算技术研究所主办的学术研讨会。"],
        ["王丽昨天从上海乘高铁前往杭州西湖考察，并与阿里巴巴集团代表进行了交流。"],
    ]

    with gr.Blocks(title="MSRA 中文命名实体识别系统") as demo:
        gr.Markdown("## MSRA 中文命名实体识别系统（BERT / DistilBERT 微调）")
        gr.Markdown("支持识别 **人名（PER）**、**地名（LOC）** 与 **机构名（ORG）** 实体及字符起止位置。")

        text_input = gr.Textbox(label="输入中文文本", lines=3, placeholder="请输入一段中文句子...")
        run_btn = gr.Button("识别实体", variant="primary")

        with gr.Row():
            highlight_out = gr.HighlightedText(label="实体高亮结果")
            table_out = gr.Dataframe(
                headers=["实体文本", "实体类型", "起始下标", "结束下标"],
                label="抽取实体明细表",
                interactive=False,
            )

        gr.Examples(examples=examples, inputs=[text_input])
        run_btn.click(fn=predict_ner, inputs=[text_input], outputs=[highlight_out, table_out])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="outputs/bert-base-chinese")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    app = build_demo(args.model_dir)
    app.launch(share=args.share)
