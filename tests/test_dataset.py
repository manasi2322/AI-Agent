import json

import pytest

from contract_investigator.dataset import REPO_ROOT, CaseType, TestCase, load_dataset
from contract_investigator.errors import InputValidationError


def test_seed_dataset_is_valid_and_offsets_are_filled():
    cases = load_dataset("eval/seed_cases.jsonl")
    assert 10 <= len([c for c in cases if c.type != CaseType.ROBUSTNESS]) <= 20
    for case in cases:
        if case.type == CaseType.ROBUSTNESS:
            continue
        text = (REPO_ROOT / case.contract).read_text(encoding="utf-8").strip()
        for span in case.expected.gold_spans:
            assert text[span.start:span.end] == span.text


def test_seed_dataset_covers_each_case_type_and_absence():
    cases = load_dataset("eval/seed_cases.jsonl")
    assert {c.type for c in cases} == set(CaseType)
    assert any(c.expected.present is False for c in cases)


BASE = {"id": "x-1", "type": "clause", "contract": "eval/contracts/saas_subscription_agreement.txt",
        "category": "Governing Law", "difficulty": "easy", "source": "synthetic"}


@pytest.mark.parametrize("expected", [
    {"present": True},  # present clause without gold span
    {"present": False, "gold_spans": [{"text": "x"}]},  # absent with gold span
    {},  # no present flag
])
def test_bad_case_shapes_rejected(expected):
    with pytest.raises(ValueError):
        TestCase.model_validate({**BASE, "expected": expected})


def test_non_verbatim_gold_span_is_reported(tmp_path):
    bad = {**BASE, "expected": {"present": True, "gold_spans": [{"text": "governed by the laws of Mars"}]}}
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(InputValidationError, match="not verbatim"):
        load_dataset(path)
