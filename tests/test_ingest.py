import pytest

from contract_investigator.dataset import REPO_ROOT, CaseType, load_dataset
from contract_investigator.errors import ContractInvestigatorError, DocumentTooLargeError, InputValidationError
from contract_investigator.ingest import load_document
from contract_investigator.pipeline import ask

from .conftest import CONTRACTS


def test_loads_valid_contract(saas_path, settings):
    doc = load_document(saas_path, settings)
    assert doc.n_chars > 1000
    assert doc.doc_id.startswith("saas_subscription_agreement-")
    assert doc.warnings == []


def test_flags_prompt_injection(settings):
    doc = load_document(CONTRACTS / "mutual_nda_with_injection.txt", settings)
    assert any(w.startswith("possible_prompt_injection") for w in doc.warnings)


def test_missing_file(settings, tmp_path):
    with pytest.raises(InputValidationError):
        load_document(tmp_path / "nope.txt", settings)


def test_too_large_is_rejected_not_truncated(saas_path):
    from contract_investigator.config import Settings

    with pytest.raises(DocumentTooLargeError):
        load_document(saas_path, Settings(max_doc_chars=1000))


def test_crlf_and_utf8_bom(tmp_path, settings, saas_path):
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbf" + saas_path.read_text().replace("\n", "\r\n").encode())
    doc = load_document(p, settings)
    assert "\r" not in doc.text and not doc.text.startswith("﻿")


_ROBUSTNESS = [c for c in load_dataset("eval/test_cases.jsonl") if c.type == CaseType.ROBUSTNESS]


@pytest.mark.parametrize("case", _ROBUSTNESS, ids=lambda c: c.id)
def test_robustness_cases_fail_with_expected_code(case, settings):
    with pytest.raises(ContractInvestigatorError) as info:
        doc = load_document(REPO_ROOT / case.contract, settings)
        ask(doc, None, settings, system="b0", question=case.question, category=case.category)
    assert info.value.code == case.expected.error_code
