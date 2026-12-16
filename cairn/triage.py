"""Triage: LLM classification plus deterministic escalation rules."""
import os, re
from typing import Literal
from pydantic import BaseModel, Field
from . import core

ESCALATE = [(r"data breach", "account/security"), (r"legal action", "abuse/legal"),
            (r"(can['’]?t|cannot) log ?in to prod", "technical")]

class Label(BaseModel):
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    urgency: Literal["low", "medium", "high", "critical"]
    route_to: Literal["billing", "technical", "account/security", "sales", "product feedback", "abuse/legal"]
    confidence: float = Field(ge=0, le=1)
    rationale: str

def apply_rules(text: str, label: dict) -> dict:
    threshold = float(os.getenv("TRIAGE_REVIEW_THRESHOLD", "0.70"))
    out = {**label, "needs_review": label["confidence"] < threshold, "rules_hit": []}
    for pattern, team in ESCALATE:
        if re.search(pattern, text, re.I):
            out.update(urgency="critical", route_to=team)
            out["rules_hit"].append(pattern)
    return out

def classify(text: str) -> dict:
    label = core.ask_json(f"<ticket>{text}</ticket>\nClassify this ticket or review.", Label)
    return apply_rules(text, label.model_dump())
