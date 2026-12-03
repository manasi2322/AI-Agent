"""Data contracts shared by every stage: what the model returns, and what the
pipeline outputs after verification."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from .categories import Category


# ---- What the model must return (enforced with a JSON schema) ------------------------
class ModelAnswer(BaseModel):
    """Raw answer as produced by the model, before verification.

    The model gives quotes as text only. Character offsets are computed by our own
    code (verify.py), never trusted from the model.
    """

    present: bool = Field(description="True if the clause/answer is in the contract.")
    answer: str = Field(description="Short plain-English answer. Empty if not present.")
    quotes: list[str] = Field(description="Verbatim excerpts from the contract that support the answer.")
    confidence: Literal["low", "medium", "high"]


MODEL_ANSWER_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "present": {"type": "boolean"},
        "answer": {"type": "string"},
        "quotes": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["present", "answer", "quotes", "confidence"],
    "additionalProperties": False,
}


# ---- What the pipeline outputs -------------------------------------------------------
class QuoteCheck(str, Enum):
    EXACT = "exact"  # found verbatim
    NORMALIZED = "normalized"  # found after collapsing whitespace / quote styles
    NOT_FOUND = "not_found"  # fabricated or paraphrased -> rejected


class Evidence(BaseModel):
    text: str
    start: int | None = None  # character offsets into the ingested document text
    end: int | None = None
    check: QuoteCheck


class FindingStatus(str, Enum):
    VERIFIED = "verified"  # present and every quote located in the source
    ABSENT = "absent"  # model says not present
    UNCERTAIN = "uncertain"  # present, but some evidence failed verification


class ToolCall(BaseModel):
    """One tool call made by the agent, kept with the finding so a reviewer can retrace it."""

    name: str
    input: dict
    is_error: bool = False
    sections: list[str] = Field(default_factory=list)  # sections shown to the model
    latency_s: float = 0.0


class Finding(BaseModel):
    system: str = "b1"  # agent | b1 | b0
    contract_id: str
    category: Category | None = None
    question: str
    present: bool
    answer: str
    confidence: Literal["low", "medium", "high"]
    status: FindingStatus
    evidence: list[Evidence]
    model: str
    latency_s: float
    cost_usd: float
    usage: dict[str, int]
    llm_calls: int = 1
    tool_calls: list[ToolCall] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
