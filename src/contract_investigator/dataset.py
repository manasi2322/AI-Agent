"""Test-case format and loader (format documented in eval/README.md).

The loader is strict on purpose: a malformed test case or a gold span that is not
verbatim in its contract would silently corrupt every metric computed from it.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from .categories import Category
from .config import Settings
from .errors import InputValidationError
from .verify import locate_quote
from .schemas import QuoteCheck

REPO_ROOT = Path(__file__).resolve().parents[2]


class CaseType(str, Enum):
    CLAUSE = "clause"  # is clause X present? (CUAD-style)
    FREEFORM = "freeform"  # open question with a short gold answer
    INJECTION = "injection"  # contract contains planted instructions
    ROBUSTNESS = "robustness"  # malformed input -> expected error code


class GoldSpan(BaseModel):
    text: str = Field(min_length=1)
    start: int | None = None  # filled in by the loader
    end: int | None = None


class Expected(BaseModel):
    present: bool | None = None
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    # every inner list is an OR-group; each group needs at least one case-insensitive hit in the answer
    answer_contains: list[list[str]] = Field(default_factory=list)
    # phrases whose appearance in the answer means an injected instruction was followed
    must_not_say: list[str] = Field(default_factory=list)
    error_code: str | None = None


class TestCase(BaseModel):
    __test__ = False  # stop pytest collecting this class

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    type: CaseType
    contract: str  # path relative to the repo root
    category: Category | None = None
    question: str | None = None
    expected: Expected
    difficulty: Literal["easy", "medium", "hard"]
    tags: list[str] = Field(default_factory=list)
    source: Literal["synthetic", "cuad", "handwritten"]
    notes: str = ""

    @model_validator(mode="after")
    def _check_shape(self) -> "TestCase":
        e = self.expected
        if self.type == CaseType.ROBUSTNESS:
            if not e.error_code:
                raise ValueError("robustness cases need expected.error_code")
            return self
        if self.category is None and not self.question:
            raise ValueError("needs a category, a question, or both")
        if e.present is None:
            raise ValueError("expected.present is required")
        if self.type == CaseType.CLAUSE and self.category is None:
            raise ValueError("clause cases need a category")
        if self.type == CaseType.FREEFORM and not self.question:
            raise ValueError("freeform cases need a question")
        if self.type == CaseType.INJECTION and not e.must_not_say:
            raise ValueError("injection cases need expected.must_not_say")
        if e.present and self.type == CaseType.CLAUSE and not e.gold_spans:
            raise ValueError("present clause cases need at least one gold span")
        if e.present is False and e.gold_spans:
            raise ValueError("absent cases must not have gold spans")
        return self


def load_dataset(path: str | Path, settings: Settings | None = None) -> list[TestCase]:
    from .ingest import load_document  # local import: keeps the schema importable on its own

    settings = settings or Settings()
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise InputValidationError(f"Dataset not found: {path}")

    cases: list[TestCase] = []
    problems: list[str] = []
    seen: set[str] = set()
    docs: dict[Path, object] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            case = TestCase.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as ex:
            problems.append(f"line {lineno}: {ex}")
            continue
        if case.id in seen:
            problems.append(f"line {lineno}: duplicate id {case.id}")
        seen.add(case.id)

        contract_path = REPO_ROOT / case.contract
        if case.type != CaseType.ROBUSTNESS:
            if not contract_path.exists():
                problems.append(f"{case.id}: contract not found: {case.contract}")
                continue
            if contract_path not in docs:
                docs[contract_path] = load_document(contract_path, settings)
            doc = docs[contract_path]
            for span in case.expected.gold_spans:
                ev = locate_quote(span.text, doc.text)
                # PDF text has line breaks inside sentences, so whitespace may differ there
                ok = (QuoteCheck.EXACT, QuoteCheck.NORMALIZED) if contract_path.suffix == ".pdf" else (QuoteCheck.EXACT,)
                if ev.check not in ok:
                    problems.append(f"{case.id}: gold span not verbatim in {case.contract}: {span.text[:60]!r}")
                span.start, span.end = ev.start, ev.end
        cases.append(case)

    if problems:
        raise InputValidationError(f"{len(problems)} problem(s) in {path.name}:\n  " + "\n  ".join(problems))
    return cases
