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
