from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    conv_id: str
    session_id: str
    turn_idx: int
    speaker: str
    text: str
    timestamp: str = ""
    dia_id: str = ""            # 新增：如 "D1:3"，与 qa.evidence 对应


@dataclass
class QAItem:
    qid: str
    conv_id: str
    question: str
    answer: str
    category: str  # e.g. single_hop, multi_hop, temporal, open_domain, adversarial
    evidence: list[str] = field(default_factory=list)


@dataclass
class FactCard:
    fact_id: str
    subject: str
    attribute: str
    value: str
    timestamp: str
    evidence_turn: str
    status: str = "active"  # active | superseded | conflicted


@dataclass
class EvalRecord:
    qid: str
    conv_id: str
    category: str
    method: str
    question: str
    gold_answer: str
    pred_answer: str
    f1: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    retrieved_tokens: int
    extra: dict[str, Any] = field(default_factory=dict)
    evidence_recall: float = -1.0   # 新增：-1 表示无法计算（如无证据标注）
    done_reason: str = ""           # 新增：stop / length，用来发现被截断的回答
