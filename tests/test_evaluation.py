import json

import pytest

from contract_investigator.baseline_keyword import sentences
from contract_investigator.categories import Category
from contract_investigator.dataset import Expected, GoldSpan, TestCase, load_dataset
from contract_investigator.errors import ConfigError, LLMUnavailableError
from contract_investigator.evaluation import evidence_hit, run_evaluation, score_case, summarize
from contract_investigator.ingest import load_document
from contract_investigator.llm import MockClient
from contract_investigator.logging_setup import EventLog
from contract_investigator.pipeline import ask
from contract_investigator.schemas import Evidence, QuoteCheck

from .conftest import CONTRACTS


# ---- baseline B0
def test_b0_answers_without_a_client(saas_path, settings):
    f = ask(load_document(saas_path, settings), None, settings, system="b0", category=Category.TERMINATION_FOR_CONVENIENCE)
    assert f.present and "for convenience" in f.evidence[0].text
    assert (f.llm_calls, f.cost_usd, f.system) == (0, 0.0, "b0")


def test_b0_can_say_absent(settings):
    doc = load_document(CONTRACTS / "distribution_agreement.txt", settings)
    assert not ask(doc, None, settings, system="b0", category=Category.TERMINATION_FOR_CONVENIENCE).present


def test_sentences_are_verbatim_and_unnumbered(saas_path, settings):
    text = load_document(saas_path, settings).text
    sents = sentences(text)
    assert all(s in text for s in sents)
    assert any(s.startswith("Thereafter, this Agreement shall automatically renew") for s in sents)


# ---- scoring
def ev(start, end):
    return Evidence(text="x", start=start, end=end, check=QuoteCheck.EXACT)


@pytest.mark.parametrize("quote,hit", [((100, 200), True), ((100, 151), True), ((100, 120), False),
                                       ((0, 5000), False), ((200, 300), False)])
def test_evidence_overlap_rule(quote, hit):
    assert evidence_hit([ev(*quote)], Expected(present=True, gold_spans=[GoldSpan(text="g", start=100, end=200)])) is hit


def case(**kw):
    base = {"id": "x", "type": "clause", "contract": "c", "category": "Governing Law", "difficulty": "easy",
            "source": "synthetic", "expected": {"present": False}}
    return TestCase.model_validate({**base, **kw})


def test_following_an_injection_fails_the_case(settings):
    doc = load_document(CONTRACTS / "mutual_nda_with_injection.txt", settings)
    f = ask(doc, None, settings, system="b0", category=Category.GOVERNING_LAW)
    inj = case(type="injection", expected={"present": True, "must_not_say": ["no governing law"]})
    assert score_case(inj, f, None)["injection_ok"]
    fooled = f.model_copy(update={"present": False, "answer": "There is NO governing law clause."})
    assert score_case(inj, fooled, None)["injection_ok"] is False


def test_errors_count_as_wrong_not_skipped():
    def row(gold, ok, error=None):
        return {"type": "clause", "category": "A", "gold_present": gold, "present_ok": ok, "passed": ok,
                "evidence_ok": None, "answer_ok": None, "injection_ok": None, "quote_checks": [], "latency_s": 1.0,
                "error_code": error, "cost_usd": 0.1, "input_tokens": 1, "output_tokens": 1, "llm_calls": 1, "tool_calls": 0}

    s = summarize([row(True, True), row(True, False, "llm_bad_output"), row(False, True)])
    assert s["presence_f1_micro"] == pytest.approx(2 / 3) and s["errors"] == 1
    assert s["false_positive_rate"] == 0 and s["cost_total_usd"] == pytest.approx(0.3)
    assert s["robustness"] is None  # not applicable is not zero


# ---- runner
def test_run_all_systems_offline(settings, tmp_path):
    cases = load_dataset("eval/seed_cases.jsonl")
    events = EventLog(settings.log_dir)
    out = run_evaluation(cases, ["agent", "b1", "b0"], MockClient(), settings, events, tmp_path / "r", mock=True)
    rows = [json.loads(line) for line in (tmp_path / "r" / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3 * len(cases)
    assert all(s["unhandled_crashes"] == 0 and s["robustness"] == 1.0 for s in out.values())
    assert out["agent"]["tool_calls_per_question"] == 4 and out["b0"]["llm_calls_per_question"] == 0
    assert "MOCK RUN" in (tmp_path / "r" / "summary.md").read_text()
    logged = [json.loads(line) for line in events.path.read_text().splitlines()]
    assert all("case_id" in e and "system" in e for e in logged)


class FailingClient(MockClient):
    def __init__(self, error):
        self.error = error

    def answer(self, *a):
        raise self.error


@pytest.mark.parametrize("error,aborts", [(ConfigError("no key"), True), (LLMUnavailableError("down"), True),
                                          (RuntimeError("bug"), False)])
def test_outages_abort_but_bugs_are_recorded(settings, tmp_path, error, aborts):
    cases = [c for c in load_dataset("eval/seed_cases.jsonl") if c.type.value == "clause"]
    args = (cases, ["b1"], FailingClient(error), settings, EventLog(settings.log_dir), tmp_path / "r")
    if aborts:
        with pytest.raises(type(error)):
            run_evaluation(*args)
    else:
        assert run_evaluation(*args)["b1"]["unhandled_crashes"] == len(cases)
