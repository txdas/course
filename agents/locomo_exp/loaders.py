from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from schemas import QAItem, Turn


CATEGORY_MAP = {"1": "multi_hop", "2": "temporal", "3": "open_domain",
                "4": "single_hop", "5": "adversarial"}


def _normalize_category(raw: Any) -> str:
    key = str(raw).strip().lower()
    if key in CATEGORY_MAP:
        return CATEGORY_MAP[key]
    return key or "unknown"


def load_locomo(path: str | Path) -> tuple[dict[str, list[Turn]], list[QAItem]]:
    """
    兼容官方 LoCoMo 列表格式（每项含 conversation / qa）与平铺字典格式。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("data", [])

    conversations: dict[str, list[Turn]] = {}
    qas: list[QAItem] = []

    for idx, item in enumerate(records):
        conv_id = str(item.get("sample_id") or item.get("conv_id") or f"conv_{idx}")
        conv_obj = item.get("conversation", {})
        turns: list[Turn] = []

        # 提取 session 时间戳（若存在）
        session_dates: dict[str, str] = {}
        for k, v in conv_obj.items():
            if k.endswith("_date_time"):
                session_dates[k.replace("_date_time", "")] = str(v)

        # 按 session_1, session_2 ... 排序
        session_keys = sorted(
            [k for k in conv_obj.keys() if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda s: int(s.split("_")[1]) if s.split("_")[1].isdigit() else 9999,
        )

        global_idx = 0
        for sk in session_keys:
            ts = session_dates.get(sk, "")
            for t in conv_obj.get(sk, []):
                text = str(t.get("text", "")).strip()
                if t.get("blip_caption"):
                    text += f" [shared image: {t['blip_caption']}]"
                turns.append(
                    Turn(
                        conv_id=conv_id,
                        session_id=sk,
                        turn_idx=global_idx,
                        speaker=str(t.get("speaker", "unknown")),
                        text=text,
                        timestamp=ts,
                        dia_id=str(t.get("dia_id", "")),
                    )
                )
                global_idx += 1

        conversations[conv_id] = turns

        for q_idx, qa in enumerate(item.get("qa", [])):
            category = _normalize_category(qa.get("category", qa.get("type", "unknown")))
            answer = qa.get("answer")
            if category == "adversarial" or answer is None:
                answer = "No information available"      # 不要用 adversarial_answer
            qas.append(
                QAItem(
                    qid=str(qa.get("id") or f"{conv_id}_q{q_idx}"),
                    conv_id=conv_id,
                    question=str(qa.get("question", "")).strip(),
                    answer=str(qa.get("answer", qa.get("adversarial_answer", ""))).strip(),
                    category=_normalize_category(qa.get("category", qa.get("type", "unknown"))),
                    evidence=[str(e) for e in qa.get("evidence", [])],
                )
            )

    return conversations, qas


def split_dev_test(
    conv_ids: list[str], qas: list[QAItem], dev_size: int = 2
) -> tuple[list[QAItem], list[QAItem]]:
    dev_convs = set(conv_ids[:dev_size])
    dev_qas = [q for q in qas if q.conv_id in dev_convs]
    test_qas = [q for q in qas if q.conv_id not in dev_convs]
    return dev_qas, test_qas
