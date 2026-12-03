"""The investigator: Claude in a tool loop over one contract.

    question -> [search / read / define]* -> submit_finding -> quote check -> Finding

The message history is append-only and `system` and `tools` never change during a run:
Opus 5.5 ties its thinking blocks to the exact conversation prefix, and a stable prefix
is also what makes prompt caching work.
"""

from __future__ import annotations

import time

from pydantic import ValidationError

from ..categories import Category
from ..config import Settings, cost_usd
from ..errors import LLMOutputError
from ..ingest import Document
from ..llm import LLMClient, LLMResult, check_stop_reason
from ..logging_setup import NULL_EVENT_LOG, EventLog, get_logger
from ..prompts import SYSTEM_AGENT, agent_question_block
from ..retrieval import ContractIndex
from ..schemas import Evidence, Finding, FindingStatus, ModelAnswer, QuoteCheck, ToolCall
from ..verify import assess
from .toolbox import Toolbox, ToolOutput
from .tools import TOOLS

log = get_logger("agent")

MIN_SEARCHES_FOR_ABSENCE = 3
NO_SUBMISSION = "You ended without submitting. Call submit_finding now with your answer."
BUDGET_SPENT = "Tool budget used up: this call was not run. Call submit_finding now with what you have."


class _Run:
    """State of one question."""

    def __init__(self, doc: Document, index: ContractIndex, settings: Settings, events: EventLog):
        self.doc, self.settings, self.events = doc, settings, events
        self.toolbox = Toolbox(index)
        self.tool_calls: list[ToolCall] = []
        self.lookups = 0  # tool calls that count against the budget
        self.rejected_quotes = False
        self.rejected_absence = False
        self.accepted: tuple[ModelAnswer, FindingStatus, list[Evidence], list[str]] | None = None

    def execute(self, name: str, args: dict) -> ToolOutput:
        t0 = time.perf_counter()
        if name == "submit_finding":
            out = self._submit(args)
        elif self.lookups >= self.settings.max_tool_calls:
            out = ToolOutput(BUDGET_SPENT, is_error=True)
        else:
            self.lookups += 1
            out = self.toolbox.run(name, args)
        latency = round(time.perf_counter() - t0, 4)
        self.tool_calls.append(ToolCall(name=name, input=args, is_error=out.is_error,
                                        sections=out.sections, latency_s=latency))
        self.events.emit("tool_call", doc_id=self.doc.doc_id, tool=name, input=args, output=out.content,
                         is_error=out.is_error, latency_s=latency)
        return out

    def _submit(self, args: dict) -> ToolOutput:
        if self.accepted:
            return ToolOutput("A finding was already accepted.", is_error=True)
        try:
            answer = ModelAnswer.model_validate(args)
        except ValidationError as e:
            return ToolOutput(f"Invalid finding: {e}", is_error=True)

        needed = min(MIN_SEARCHES_FOR_ABSENCE, self.settings.max_tool_calls)
        done = len(self.toolbox.searches)
        budget_left = self.lookups < self.settings.max_tool_calls
        if not answer.present and done < needed and budget_left and not self.rejected_absence:
            self.rejected_absence = True
            return ToolOutput(f"Not accepted yet: absence needs {needed} differently worded searches and you made "
                              f"{done}. Search again, then resubmit.", is_error=True)

        status, evidence, warnings = assess(answer, self.doc.text)
        if status == FindingStatus.UNCERTAIN and not self.rejected_quotes:
            self.rejected_quotes = True
            missing = [e.text for e in evidence if e.check == QuoteCheck.NOT_FOUND]
            reason = (f"these quotes are not verbatim in the contract: {missing}" if missing
                      else "a finding with present=true needs at least one quote")
            return ToolOutput(f"Not accepted: {reason}. Copy the exact text and resubmit.", is_error=True)
        self.accepted = (answer, status, evidence, warnings)
        return ToolOutput("Accepted.")


def investigate(
    doc: Document,
    index: ContractIndex,
    client: LLMClient,
    settings: Settings,
    question: str,
    category: Category | None = None,
    events: EventLog = NULL_EVENT_LOG,
) -> Finding:
    t0 = time.perf_counter()
    run = _Run(doc, index, settings, events)
    messages: list[dict] = [
        {"role": "user", "content": agent_question_block(question, category, run.toolbox.outline())}
    ]
    usage: dict[str, int] = {}
    cost, turns, reprompted = 0.0, 0, False
    result: LLMResult | None = None

    # Lookups are capped by the budget. The extra turns leave room for a budget notice, a
    # re-prompt and the two possible resubmissions, and stop a model that never submits.
    max_turns = settings.max_tool_calls + 5
    while run.accepted is None:
        if turns >= max_turns:
            raise LLMOutputError(f"Agent did not submit a valid finding within {max_turns} turns")
        turns += 1
        result = client.converse(SYSTEM_AGENT, messages, TOOLS)
        call_cost = cost_usd(result.model, result.usage)
        cost += call_cost
        for key, value in result.usage.items():
            usage[key] = usage.get(key, 0) + value
        events.emit("llm_call", doc_id=doc.doc_id, turn=turns, model=result.model, cost_usd=call_cost,
                    latency_s=round(result.latency_s, 3), stop_reason=result.stop_reason,
                    request_id=result.request_id, output=result.text, **result.usage)
        check_stop_reason(result, settings)

        if result.content:
            messages.append({"role": "assistant", "content": result.content})  # unchanged, thinking included
        calls = [b for b in result.content if b.type == "tool_use"]
        if not calls:
            if reprompted:
                raise LLMOutputError("Agent ended twice without calling submit_finding")
            reprompted = True
            messages.append({"role": "user", "content": NO_SUBMISSION})
            continue
        # Every result goes back in one user message, failed calls included.
        results = []
        for call in calls:
            out = run.execute(call.name, dict(call.input))
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": out.content,
                            "is_error": out.is_error})
        messages.append({"role": "user", "content": results})

    answer, status, evidence, warnings = run.accepted
    return Finding(
        system="agent", contract_id=doc.doc_id, category=category, question=question, present=answer.present,
        answer=answer.answer, confidence=answer.confidence, status=status, evidence=evidence, model=result.model,
        latency_s=round(time.perf_counter() - t0, 3), cost_usd=cost, usage=usage, llm_calls=turns,
        tool_calls=run.tool_calls, warnings=[*doc.warnings, *warnings],
    )


