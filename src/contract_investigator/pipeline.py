"""Hello-world pipeline: contract + question -> one Claude call -> verified Finding.

This is the "single call" path: the same shape as baseline B1. Phase 3 adds the
retrieval index and the tool-using investigator agent (agent/) in front of the same
verification and output stages, so both can be compared on identical inputs.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from .categories import DEFAULT_QUESTIONS, Category
from .config import Settings, cost_usd
from .errors import InvalidQuestionError, LLMOutputError
from .ingest import Document
from .llm import LLMClient
from .logging_setup import NULL_EVENT_LOG, EventLog, get_logger
from .prompts import SYSTEM_SINGLE_CALL
from .schemas import MODEL_ANSWER_JSON_SCHEMA, Finding, FindingStatus, ModelAnswer, QuoteCheck
from .verify import verify_quotes

log = get_logger("pipeline")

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


def ask(
    doc: Document,
    client: LLMClient,
    settings: Settings,
    *,
    question: str | None = None,
    category: Category | None = None,
    events: EventLog = NULL_EVENT_LOG,
) -> Finding:
    question = _validate_question(question, category)
    events.emit("question", doc_id=doc.doc_id, category=category.value if category else None, question=question)

    try:
        result = client.answer(SYSTEM_SINGLE_CALL, doc.text, question, category, MODEL_ANSWER_JSON_SCHEMA)
    except Exception as e:
        events.emit("error", doc_id=doc.doc_id, stage="llm", error_type=type(e).__name__,
                    code=getattr(e, "code", "unhandled"), message=str(e))
        raise
    cost = cost_usd(result.model, result.usage)
    events.emit("llm_call", doc_id=doc.doc_id, model=result.model, latency_s=round(result.latency_s, 3),
                cost_usd=cost, stop_reason=result.stop_reason, request_id=result.request_id, **result.usage)

    try:
        parsed = _parse_answer(result.text)
    except LLMOutputError as e:
        events.emit("error", doc_id=doc.doc_id, stage="parse", code=e.code, message=str(e)[:500])
        raise

    warnings = list(doc.warnings)
    evidence = verify_quotes(parsed.quotes, doc.text)
    failed = [e for e in evidence if e.check == QuoteCheck.NOT_FOUND]
    if not parsed.present:
        status = FindingStatus.ABSENT
        if parsed.quotes:
            warnings.append("answer_absent_but_quotes_given")
    elif not evidence:
        status = FindingStatus.UNCERTAIN
        warnings.append("present_without_evidence")
    elif failed:
        status = FindingStatus.UNCERTAIN
        warnings.append(f"{len(failed)}_of_{len(evidence)}_quotes_not_found_in_source")
    else:
        status = FindingStatus.VERIFIED

    events.emit("verification", doc_id=doc.doc_id, status=status.value,
                quotes=len(evidence), exact=sum(e.check == QuoteCheck.EXACT for e in evidence),
                normalized=sum(e.check == QuoteCheck.NORMALIZED for e in evidence), not_found=len(failed))
    log.info("%s | %s -> %s (%.1fs, $%.4f)", doc.doc_id, category.value if category else "free-form",
             status.value, result.latency_s, cost)

    return Finding(
        contract_id=doc.doc_id, category=category, question=question, present=parsed.present,
        answer=parsed.answer, confidence=parsed.confidence, status=status, evidence=evidence,
        model=result.model, latency_s=round(result.latency_s, 3), cost_usd=cost, usage=result.usage,
        warnings=warnings,
    )
