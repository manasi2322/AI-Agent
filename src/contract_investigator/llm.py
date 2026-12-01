"""Model access layer.

`ClaudeClient` wraps the Anthropic SDK; `MockClient` is a deterministic offline stand-in
with the same interface, used for tests, CI and demos without an API key. Both return
an `LLMResult`, so the pipeline never touches SDK types directly.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Protocol

import anthropic

from .categories import Category
from .config import Settings
from .errors import ConfigError, LLMError, LLMOutputError, LLMRefusalError, LLMUnavailableError
from .logging_setup import NULL_EVENT_LOG, EventLog, get_logger
from .prompts import contract_block, question_block

log = get_logger("llm")

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class LLMResult:
    text: str  # raw JSON text from the model
    model: str  # model that actually served the request (may differ after a fallback)
    usage: dict[str, int]
    latency_s: float
    stop_reason: str
    request_id: str | None = None


class LLMClient(Protocol):
    name: str

    def answer(self, system: str, contract_text: str, question: str, category: Category | None,
               json_schema: dict) -> LLMResult: ...


# ----------------------------------------------------------------------------------------
class ClaudeClient:
    """Single structured-output call to Claude. Retries for 429/5xx/connection errors are
    handled by the SDK (CI_MAX_RETRIES); this class maps what is left to our errors."""

    def __init__(self, settings: Settings, events: EventLog = NULL_EVENT_LOG):
        self.settings = settings
        self.events = events
        self.name = settings.model
        try:
            self._client = anthropic.Anthropic(timeout=float(settings.timeout_s), max_retries=settings.max_retries)
        except anthropic.AnthropicError as e:
            raise ConfigError(f"Could not create Anthropic client (is ANTHROPIC_API_KEY set?): {e}") from e

    def answer(self, system, contract_text, question, category, json_schema) -> LLMResult:
        s = self.settings
        params = dict(
            model=s.model,
            max_tokens=s.max_tokens,
            system=system,
            messages=[{
                "role": "user",
                "content": [
                    # cache breakpoint after the contract: later questions on the same
                    # contract read it from cache at ~5% of the input price
                    {"type": "text", "text": contract_block(contract_text), "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": question_block(question, category)},
                ],
            }],
            output_config={"effort": s.effort, "format": {"type": "json_schema", "schema": json_schema}},
        )
        t0 = time.perf_counter()
        try:
            if s.refusal_fallback:
                response = self._client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
            else:
                response = self._client.messages.create(**params)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise ConfigError(f"Anthropic API rejected the credentials: {e.message}") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Request rejected by the API (400): {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMUnavailableError(f"Rate limited after {s.max_retries} retries") from e
        except anthropic.APIStatusError as e:
            raise LLMUnavailableError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:  # includes APITimeoutError
            raise LLMUnavailableError(f"Could not reach the API: {e}") from e
        except anthropic.AnthropicError as e:  # e.g. no credentials resolved at request time
            raise ConfigError(f"Anthropic client error (is ANTHROPIC_API_KEY set?): {e}") from e
        except TypeError as e:
            # the SDK raises a bare TypeError when no credentials can be resolved
            if "authentication" in str(e).lower():
                raise ConfigError("No Anthropic credentials found: set ANTHROPIC_API_KEY in .env "
                                  "or the environment, or use --mock") from e
            raise
        latency = time.perf_counter() - t0

        u = response.usage
        usage = {
            "input_tokens": u.input_tokens or 0,
            "output_tokens": u.output_tokens or 0,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        }
        request_id = getattr(response, "_request_id", None)
        if response.model != s.model:
            log.warning("Request served by fallback model %s (requested %s)", response.model, s.model)
            self.events.emit("refusal_fallback", requested=s.model, served=response.model, request_id=request_id)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMRefusalError(f"Model declined the request: {getattr(details, 'category', None)}")
        if response.stop_reason == "max_tokens":
            raise LLMOutputError(f"Output truncated at max_tokens={s.max_tokens}")
        text = next((b.text for b in response.content if b.type == "text"), "")
        if not text:
            raise LLMOutputError(f"No text block in response (stop_reason={response.stop_reason})")
        return LLMResult(text=text, model=response.model, usage=usage, latency_s=latency,
                         stop_reason=response.stop_reason, request_id=request_id)


# ----------------------------------------------------------------------------------------
_MOCK_KEYWORDS: dict[Category, list[str]] = {
    Category.GOVERNING_LAW: ["governed by", "laws of", "governing law"],
    Category.EXPIRATION_DATE: ["initial term", "expire", "until"],
    Category.RENEWAL_TERM: ["automatically renew", "renewal term", "successive"],
    Category.NOTICE_PERIOD_TO_TERMINATE_RENEWAL: ["notice of non-renewal", "prior to the end", "days before"],
    Category.TERMINATION_FOR_CONVENIENCE: ["for convenience", "without cause", "for any reason"],
    Category.CHANGE_OF_CONTROL: ["change of control", "merger", "acquisition"],
    Category.ANTI_ASSIGNMENT: ["assign", "transfer this agreement"],
    Category.NON_COMPETE: ["compete", "competitive", "non-competition"],
    Category.CAP_ON_LIABILITY: ["shall not exceed", "aggregate liability", "limitation of liability"],
    Category.UNCAPPED_LIABILITY: ["shall not apply to", "exclusions from", "not be limited"],
}
_SENTENCE_RE = re.compile(r"[^\n]+")  # contract clauses are one per line/paragraph


class MockClient:
    """Offline stand-in: picks the sentence with the most category keywords.

    It exists to exercise the whole pipeline (validation, verification, logging) with
    no network or key. Its answers are naive and are NOT an evaluation baseline; B0 in
    the evaluation plan is a separate, tuned keyword baseline.
    """

    name = "mock"

    def __init__(self, settings: Settings | None = None, events: EventLog = NULL_EVENT_LOG):
        self.events = events

    def answer(self, system, contract_text, question, category, json_schema) -> LLMResult:
        t0 = time.perf_counter()
        keywords = _MOCK_KEYWORDS.get(category) if category else None
        if not keywords:
            keywords = [w for w in re.findall(r"[a-z]{5,}", question.lower())]
        best, best_score = None, 0
        for m in _SENTENCE_RE.finditer(contract_text):
            sentence = re.sub(r"^\d+(\.\d+)*\s+", "", m.group(0).strip())  # drop "4.2 " numbering
            score = sum(sentence.lower().count(k) for k in keywords)
            if score > best_score:
                best, best_score = sentence, score
        payload = {
            "present": best is not None,
            "answer": f"[mock] Best keyword match: {best[:160]}" if best else "[mock] No keyword match found.",
            "quotes": [best] if best else [],
            "confidence": "low",
        }
        usage = {"input_tokens": len(contract_text) // 4, "output_tokens": 60,
                 "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        return LLMResult(text=json.dumps(payload), model="mock", usage=usage,
                         latency_s=time.perf_counter() - t0, stop_reason="end_turn")


def make_client(settings: Settings, events: EventLog = NULL_EVENT_LOG, mock: bool = False) -> LLMClient:
    return MockClient(settings, events) if mock else ClaudeClient(settings, events)
