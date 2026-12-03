"""Answer one question about one contract with a chosen system.

    agent  tool-using investigator over the retrieval index   (agent/investigator.py)
    b1     baseline: one Claude call with the whole contract  (_single_call below)
    b0     baseline: keyword rules, no LLM                    (baseline_keyword.py)

Every system takes the same validated input and goes through the same quote check and
event log, so their results can be compared directly.
"""

from __future__ import annotations

import json
import time

from pydantic import ValidationError

from .agent.investigator import investigate
from .baseline_keyword import keyword_baseline
from .categories import DEFAULT_QUESTIONS, Category
from .config import Settings, cost_usd
from .errors import InvalidQuestionError, LLMOutputError
from .ingest import Document
from .llm import LLMClient, check_stop_reason
from .logging_setup import NULL_EVENT_LOG, EventLog, get_logger
from .prompts import SYSTEM_SINGLE_CALL
from .retrieval import ContractIndex, build_index
from .schemas import MODEL_ANSWER_JSON_SCHEMA, Finding, ModelAnswer, QuoteCheck
from .verify import assess

log = get_logger("pipeline")

SYSTEMS = ("agent", "b1", "b0")
MAX_QUESTION_CHARS = 1000


def _validate_question(question: str | None, category: Category | None) -> str:
    if question is None or not question.strip():
        if category is None:
            raise InvalidQuestionError("Provide a question, a category, or both")
        return DEFAULT_QUESTIONS[category]
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise InvalidQuestionError(f"Question is {len(question)} characters; limit is {MAX_QUESTION_CHARS}")
    return question


def _parse_answer(raw: str) -> ModelAnswer:
    try:
        return ModelAnswer.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as e:
        raise LLMOutputError(f"Model output did not match the answer schema: {e}") from e


def _single_call(doc: Document, client: LLMClient, settings: Settings, question: str,
                 category: Category | None, events: EventLog) -> Finding:
    t0 = time.perf_counter()
    result = client.answer(SYSTEM_SINGLE_CALL, doc.text, question, category, MODEL_ANSWER_JSON_SCHEMA)
    cost = cost_usd(result.model, result.usage)
    events.emit("llm_call", doc_id=doc.doc_id, turn=1, model=result.model, latency_s=round(result.latency_s, 3),
                cost_usd=cost, stop_reason=result.stop_reason, request_id=result.request_id, output=result.text,
                **result.usage)
    check_stop_reason(result, settings)
    answer = _parse_answer(result.text)
    status, evidence, warnings = assess(answer, doc.text)
    return Finding(
        system="b1", contract_id=doc.doc_id, category=category, question=question, present=answer.present,
        answer=answer.answer, confidence=answer.confidence, status=status, evidence=evidence, model=result.model,
        latency_s=round(time.perf_counter() - t0, 3), cost_usd=cost, usage=result.usage,
        warnings=[*doc.warnings, *warnings],
    )


def ask(
    doc: Document,
    client: LLMClient | None,
    settings: Settings,
    *,
    system: str = "agent",
    question: str | None = None,
    category: Category | None = None,
    index: ContractIndex | None = None,
    events: EventLog = NULL_EVENT_LOG,
) -> Finding:
    """`index` lets callers reuse one contract's index across questions."""
    try:
        question = _validate_question(question, category)
        events.emit("question", doc_id=doc.doc_id, system=system, question=question,
                    category=category.value if category else None)
        if system == "agent":
            finding = investigate(doc, index or build_index(doc, settings, events), client, settings,
                                  question, category, events)
        elif system == "b1":
            finding = _single_call(doc, client, settings, question, category, events)
        elif system == "b0":
            finding = keyword_baseline(doc, question, category)
        else:
            raise ValueError(f"Unknown system {system!r}; choose from {SYSTEMS}")
    except Exception as e:
        events.emit("error", doc_id=doc.doc_id, system=system, error_type=type(e).__name__,
                    code=getattr(e, "code", "unhandled"), message=str(e)[:500])
        raise

    checks = [e.check for e in finding.evidence]
    events.emit("verification", doc_id=doc.doc_id, status=finding.status.value, quotes=len(checks),
                exact=checks.count(QuoteCheck.EXACT), normalized=checks.count(QuoteCheck.NORMALIZED),
                not_found=checks.count(QuoteCheck.NOT_FOUND))
    events.emit("finding", **finding.model_dump(mode="json"))
    log.info("%s | %s | %s -> %s (%d LLM calls, %d tool calls, %.1fs, $%.4f)", system, doc.doc_id,
             category.value if category else "free-form", finding.status.value, finding.llm_calls,
             len(finding.tool_calls), finding.latency_s, finding.cost_usd)
    return finding
