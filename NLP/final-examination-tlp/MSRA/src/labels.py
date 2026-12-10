LABEL_LIST = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
]

LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}


def b_to_i_label(label: str) -> str:
    """当一个原始词/字被拆分为多个子词时，后续子词若原为 B-XXX，应转为 I-XXX。"""
    if label.startswith("B-"):
        return "I-" + label[2:]
    return label
