"""Model access layer.

`ClaudeClient` wraps the Anthropic SDK; `MockClient` is a deterministic offline stand-in
with the same interface, used for tests, CI and demos without an API key. Both return
an `LLMResult`, so the pipeline never touches SDK types directly.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol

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
    text: str  # text blocks of the response, joined
    model: str  # model that actually served the request (may differ after a fallback)
    usage: dict[str, int]
    latency_s: float
    stop_reason: str
    request_id: str | None = None
    content: list[Any] = field(default_factory=list)  # raw blocks, replayed unchanged in the tool loop
    stop_category: str | None = None  # set on refusals


class LLMClient(Protocol):
    name: str

    def answer(self, system: str, contract_text: str, question: str, category: Category | None,
               json_schema: dict) -> LLMResult:
        """One structured-output call with the full contract (baseline B1)."""

    def converse(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResult:
        """One turn of the agent's tool loop."""


def check_stop_reason(result: LLMResult, settings: Settings) -> None:
    """Raise if the response is unusable. Called after the call is logged, because a refused
    or truncated response may still have been billed."""
    if result.stop_reason == "refusal":
        raise LLMRefusalError(f"Model declined the request: {result.stop_category}")
    if result.stop_reason in ("max_tokens", "model_context_window_exceeded"):
        raise LLMOutputError(f"Output truncated ({result.stop_reason}, max_tokens={settings.max_tokens})")


# ----------------------------------------------------------------------------------------
class ClaudeClient:
    """Anthropic Messages API. Retries for 429/5xx/connection errors are handled by the SDK
    (CI_MAX_RETRIES); this class maps what is left to our errors."""

    def __init__(self, settings: Settings, events: EventLog = NULL_EVENT_LOG):
        self.settings = settings
        self.events = events
        self.name = settings.model
        try:
            self._client = anthropic.Anthropic(timeout=float(settings.timeout_s), max_retries=settings.max_retries)
        except anthropic.AnthropicError as e:
            raise ConfigError(f"Could not create Anthropic client (is ANTHROPIC_API_KEY set?): {e}") from e

    def answer(self, system, contract_text, question, category, json_schema) -> LLMResult:
        return self._create(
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
            output_config={"effort": self.settings.effort, "format": {"type": "json_schema", "schema": json_schema}},
        )

    def converse(self, system, messages, tools) -> LLMResult:
        return self._create(
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},  # caches the growing history between turns
            output_config={"effort": self.settings.effort},
        )

    def _create(self, **params) -> LLMResult:
        s = self.settings
        params.update(model=s.model, max_tokens=s.max_tokens)
        t0 = time.perf_counter()
        try:
            if s.refusal_fallback:
                response = self._client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
            else:
                response = self._client.messages.create(**params)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise ConfigError(f"Anthropic API rejected the credentials: {e.message}") from e
        except (anthropic.NotFoundError, anthropic.PaymentRequiredError) as e:  # bad CI_MODEL, no credit
            raise ConfigError(f"Anthropic API error {e.status_code} (check CI_MODEL and billing): {e.message}") from e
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

        return LLMResult(
            text="".join(b.text for b in response.content if b.type == "text"),
            model=response.model, usage=usage, latency_s=latency, stop_reason=response.stop_reason,
            request_id=request_id, content=response.content,
            stop_category=getattr(getattr(response, "stop_details", None), "category", None),
        )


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


def _keywords(question: str, category: Category | None) -> list[str]:
    return _MOCK_KEYWORDS[category] if category else re.findall(r"[a-z]{5,}", question.lower())


def _best_line(text: str, keywords: list[str]) -> str | None:
    """The line (contract clauses are one per line) with the most keyword hits."""
    best, best_score = None, 0
    for line in text.splitlines():
        clause = re.sub(r"^\d+(\.\d+)*\.?\s+", "", line.strip())  # drop "4.2 " numbering
        score = sum(clause.lower().count(k) for k in keywords)
        if score > best_score:
            best, best_score = clause, score
    return best


def _mock_payload(best: str | None) -> dict:
    return {
        "present": best is not None,
        "answer": f"[mock] Best keyword match: {best}" if best else "[mock] No keyword match found.",
        "quotes": [best] if best else [],
        "confidence": "low",
    }


class MockClient:
    """Offline stand-in: a fixed keyword policy behind the same interface as ClaudeClient.

    It exercises the whole pipeline (retrieval, tool loop, verification, logging) with no
    network or key. Its answers are naive and say nothing about Claude's quality; B0 is
    the keyword baseline to compare against.
    """

    name = "mock"

    def __init__(self, settings: Settings | None = None, events: EventLog = NULL_EVENT_LOG):
        self.events = events

    @staticmethod
    def _result(prompt_chars: int, text: str, stop_reason: str, content: list, t0: float) -> LLMResult:
        usage = {"input_tokens": prompt_chars // 4, "output_tokens": 60,
                 "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        return LLMResult(text=text, model="mock", usage=usage, latency_s=time.perf_counter() - t0,
                         stop_reason=stop_reason, content=content)

    def answer(self, system, contract_text, question, category, json_schema) -> LLMResult:
        t0 = time.perf_counter()
        payload = _mock_payload(_best_line(contract_text, _keywords(question, category)))
        return self._result(len(contract_text), json.dumps(payload), "end_turn", [], t0)

    def converse(self, system, messages, tools) -> LLMResult:
        """Turn 1: three searches in parallel. Turn 2: submit the best line they returned."""
        t0 = time.perf_counter()
        prompt = messages[0]["content"]
        m = re.search(r"^Clause category: (.+)$", prompt, re.MULTILINE)
        category = Category(m.group(1)) if m else None
        keywords = _keywords(prompt.rsplit("Question: ", 1)[1], category)
        if len(messages) == 1:
            queries = keywords[:3] if category else [" ".join(keywords), " ".join(keywords[::2]), " ".join(keywords[1::2])]
            calls = [("search_contract", {"query": q or "agreement", "k": 5}) for q in queries]
        else:
            passages = []
            for result in (r for m in messages if isinstance(m["content"], list) for r in m["content"]
                           if isinstance(r, dict) and r.get("type") == "tool_result"):
                if result["content"].startswith("["):
                    passages += [p["text"] for p in json.loads(result["content"])]
            calls = [("submit_finding", _mock_payload(_best_line("\n".join(passages), keywords)))]
        content = [SimpleNamespace(type="tool_use", id=f"mock_{len(messages)}_{i}", name=name, input=args)
                   for i, (name, args) in enumerate(calls)]
        return self._result(sum(len(str(m["content"])) for m in messages), "", "tool_use", content, t0)


def make_client(settings: Settings, events: EventLog = NULL_EVENT_LOG, mock: bool = False) -> LLMClient:
    return MockClient(settings, events) if mock else ClaudeClient(settings, events)
