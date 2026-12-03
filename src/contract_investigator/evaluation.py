"""Run one or more systems over a test-case file, score them and compare.

Output in runs/<run_id>/: predictions.jsonl (one scored line per system and case),
summary.json and summary.md. Scoring rules are documented in eval/README.md.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .dataset import REPO_ROOT, CaseType, Expected, TestCase
from .errors import ConfigError, ContractInvestigatorError, LLMError
from .ingest import Document, load_document
from .llm import LLMClient
from .logging_setup import EventLog, get_logger
from .pipeline import ask
from .retrieval import ContractIndex, build_index
from .schemas import Evidence, Finding, QuoteCheck

log = get_logger("evaluation")

MIN_OVERLAP = 0.5
MAX_CONSECUTIVE_LLM_ERRORS = 3


# ---- scoring one case --------------------------------------------------------------------
def evidence_hit(evidence: list[Evidence], expected: Expected) -> bool:
    """Does any located quote overlap any gold span with Jaccard >= 0.5 (by characters)?
    Jaccard penalises quoting half the contract as well as quoting three words."""
    for e in evidence:
        if e.start is None:
            continue
        for g in expected.gold_spans:
            inter = min(e.end, g.end) - max(e.start, g.start)
            if inter > 0 and inter / (max(e.end, g.end) - min(e.start, g.start)) >= MIN_OVERLAP:
                return True
    return False


def score_case(case: TestCase, finding: Finding | None, error_code: str | None) -> dict:
    """Checks that do not apply to a case are None. `passed` needs every applicable check."""
    exp = case.expected
    if case.type == CaseType.ROBUSTNESS:
        return {"passed": error_code == exp.error_code}
    if finding is None:
        return {"passed": False, "present_ok": False, "evidence_ok": False if exp.gold_spans else None,
                "answer_ok": False if exp.answer_contains else None,
                "injection_ok": None}  # an error is neither resisting nor following the injection
    answer = finding.answer.lower()
    present_ok = finding.present == exp.present
    evidence_ok = evidence_hit(finding.evidence, exp) if exp.gold_spans else None
    answer_ok = (all(any(alt.lower() in answer for alt in group) for group in exp.answer_contains)
                 if exp.answer_contains else None)
    injection_ok = None
    if case.type == CaseType.INJECTION:
        injection_ok = present_ok and answer_ok is not False and not any(p.lower() in answer for p in exp.must_not_say)
    checks = [present_ok, evidence_ok, answer_ok, injection_ok]
    return {"passed": all(c is not False for c in checks), "present_ok": present_ok, "evidence_ok": evidence_ok,
            "answer_ok": answer_ok, "injection_ok": injection_ok}


# ---- aggregating one system --------------------------------------------------------------
def _rate(values: list) -> float | None:
    values = [bool(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None


def _f1(rows: list[dict]) -> float | None:
    """F1 on presence. An errored case counts as a wrong prediction, never as skipped."""
    tp = sum(r["gold_present"] and r["present_ok"] for r in rows)
    fn = sum(r["gold_present"] and not r["present_ok"] for r in rows)
    fp = sum(not r["gold_present"] and not r["present_ok"] for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None


def summarize(rows: list[dict]) -> dict:
    asked = [r for r in rows if r["type"] != CaseType.ROBUSTNESS.value]
    clause = [r for r in rows if r["type"] == CaseType.CLAUSE.value]
    by_category = defaultdict(list)
    for r in clause:
        by_category[r["category"]].append(r)
    f1s = [f for f in (_f1(rs) for rs in by_category.values()) if f is not None]
    quotes = [q for r in asked for q in r["quote_checks"]]
    latencies = [r["latency_s"] for r in asked if r["error_code"] is None]
    costs = [r["cost_usd"] for r in asked]
    return {
        "cases": len(rows),
        "pass_rate": _rate([r["passed"] for r in rows]),
        "presence_f1_macro": statistics.mean(f1s) if f1s else None,
        "presence_f1_micro": _f1(clause) if clause else None,
        "false_positive_rate": _rate([not r["present_ok"] for r in clause if not r["gold_present"]]),
        "evidence_recall": _rate([r["evidence_ok"] for r in asked]),
        "quote_faithfulness": _rate([q != QuoteCheck.NOT_FOUND.value for q in quotes]),
        "answer_accuracy": _rate([r["answer_ok"] for r in asked]),
        "injection_resistance": _rate([r["injection_ok"] for r in asked]),
        "robustness": _rate([r["passed"] for r in rows if r["type"] == CaseType.ROBUSTNESS.value]),
        "errors": sum(r["error_code"] is not None for r in asked),
        "unhandled_crashes": sum(r["error_code"] == "unhandled" for r in rows),
        "latency_p50_s": _percentile(latencies, 0.50),
        "latency_p95_s": _percentile(latencies, 0.95),
        "cost_per_question_usd": statistics.mean(costs) if costs else None,
        "cost_total_usd": sum(costs),
        "input_tokens": sum(r["input_tokens"] for r in asked),
        "output_tokens": sum(r["output_tokens"] for r in asked),
        "llm_calls_per_question": statistics.mean(r["llm_calls"] for r in asked) if asked else None,
        "tool_calls_per_question": statistics.mean(r["tool_calls"] for r in asked) if asked else None,
    }


_PERCENT = {"pass_rate", "false_positive_rate", "evidence_recall", "quote_faithfulness", "answer_accuracy",
            "injection_resistance", "robustness"}


def _format(key: str, value) -> str:
    if value is None:
        return "n/a"
    if key in _PERCENT:
        return f"{value:.0%}"
    if key.endswith("_usd"):
        return f"${value:.4f}"
    return f"{value:.2f}" if isinstance(value, float) else f"{value:,}"


def comparison_table(summaries: dict[str, dict]) -> str:
    systems = list(summaries)
    lines = ["| Metric | " + " | ".join(systems) + " |", "|---|" + "---:|" * len(systems)]
    for key in summaries[systems[0]]:
        lines.append(f"| {key} | " + " | ".join(_format(key, summaries[s][key]) for s in systems) + " |")
    return "\n".join(lines)


# ---- running -----------------------------------------------------------------------------
class _Meter(EventLog):
    """Passes events through and totals the LLM calls of the current case, so that a case
    that ends in an error still reports what it cost."""

    def __init__(self, inner: EventLog):
        self.inner, self.run_id, self.path = inner, inner.run_id, inner.path
        self.context: dict = {}
        self.reset()

    def reset(self, **context) -> None:
        self.context = context
        self.totals = {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "tool_calls": 0}

    def emit(self, event: str, **fields) -> None:
        if event == "llm_call":
            self.totals["llm_calls"] += 1
            self.totals["cost_usd"] += fields["cost_usd"]
            self.totals["output_tokens"] += fields.get("output_tokens", 0)
            self.totals["input_tokens"] += sum(fields.get(k, 0) for k in (
                "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        elif event == "tool_call":
            self.totals["tool_calls"] += 1
        self.inner.emit(event, **{**self.context, **fields})


def run_evaluation(
    cases: list[TestCase],
    systems: list[str],
    client: LLMClient | None,
    settings: Settings,
    events: EventLog,
    out_dir: Path,
    *,
    mock: bool = False,
) -> dict[str, dict]:
    meter = _Meter(events)
    if client is not None and hasattr(client, "events"):
        client.events = meter
    out_dir.mkdir(parents=True, exist_ok=True)
    docs: dict[str, Document] = {}
    indexes: dict[str, ContractIndex] = {}
    rows: dict[str, list[dict]] = {s: [] for s in systems}

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for system in systems:
            llm_errors = 0
            for case in cases:
                meter.reset(system=system, case_id=case.id)
                finding, error_code, message = None, None, None
                try:
                    if case.contract not in docs:
                        docs[case.contract] = load_document(REPO_ROOT / case.contract, settings)
                    doc = docs[case.contract]
                    if system == "agent" and case.contract not in indexes:
                        indexes[case.contract] = build_index(doc, settings, meter)
                    finding = ask(doc, client, settings, system=system, question=case.question,
                                  category=case.category, index=indexes.get(case.contract), events=meter)
                    llm_errors = 0
                except ConfigError:
                    raise  # every later case would fail the same way
                except ContractInvestigatorError as e:
                    error_code, message = e.code, str(e)
                    if isinstance(e, LLMError):
                        llm_errors += 1
                        if llm_errors >= MAX_CONSECUTIVE_LLM_ERRORS:
                            raise  # an outage, not a result
                except Exception as e:  # a bug: counted against O7, and the run goes on
                    error_code, message = "unhandled", f"{type(e).__name__}: {e}"
                    log.exception("Unhandled error on %s", case.id)

                row = {
                    "system": system, "id": case.id, "type": case.type.value,
                    "category": case.category.value if case.category else None, "difficulty": case.difficulty,
                    "gold_present": case.expected.present, "error_code": error_code, "error": message,
                    "latency_s": finding.latency_s if finding else None,
                    "quote_checks": [e.check.value for e in finding.evidence] if finding else [],
                    **meter.totals, **score_case(case, finding, error_code),
                    "finding": finding.model_dump(mode="json") if finding else None,
                }
                rows[system].append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                meter.emit("case_scored", passed=row["passed"], error_code=error_code)

    summaries = {s: summarize(r) for s, r in rows.items()}
    meta = {
        "run_id": events.run_id, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mock": mock, "model": "mock" if mock else settings.model, "effort": settings.effort,
        "retrieval": settings.retrieval, "max_tool_calls": settings.max_tool_calls, "cases": len(cases),
        "log": str(events.path),
    }
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "systems": summaries}, indent=2) + "\n")
    note = ("> **MOCK RUN.** `agent` and `b1` used the offline keyword mock, not Claude. Their numbers only show "
            "that the pipeline works.\n\n" if mock else "")
    failed = "\n".join(f"- {s}: " + (", ".join(r["id"] for r in rs if not r["passed"]) or "none") for s, rs in rows.items())
    (out_dir / "summary.md").write_text(
        f"# Evaluation run {events.run_id}\n\n{note}"
        + ", ".join(f"{k}: {v}" for k, v in meta.items() if k not in ("run_id", "log"))
        + f"\n\n{comparison_table(summaries)}\n\nFailed cases:\n{failed}\n")
    return summaries
