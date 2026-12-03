"""Baseline B0: keyword rules, no LLM, $0.

Clause categories: each sentence is scored with that category's weighted patterns; the
clause is "present" if the best sentence reaches THRESHOLD. Free-form questions: the top
BM25 sentence is always returned, because B0 has no way to tell that an answer is missing.

The patterns are ordinary contract phrasings. THRESHOLD is to be tuned on the CUAD dev
split (docs/05), not on eval/test_cases.jsonl.
"""

from __future__ import annotations

import re
import time

from .categories import Category
from .ingest import Document
from .retrieval import tokenize
from .schemas import Finding, ModelAnswer
from .verify import assess

THRESHOLD = 1.0

PATTERNS: dict[Category, list[tuple[str, float]]] = {
    Category.GOVERNING_LAW: [(r"governed by.{0,60}\blaws?\b", 1.0), (r"\blaws of\b", 0.5), (r"construed (in accordance|under)", 0.5)],
    Category.EXPIRATION_DATE: [(r"\bshall expire\b|\bexpires? on\b", 1.0), (r"\binitial term\b", 0.6), (r"continues? (in effect )?(for|until)|remain in (effect|force)", 0.6)],
    Category.RENEWAL_TERM: [(r"automatically (renew|extend)", 1.0), (r"\brenew(al|ed|s)?\b", 0.5), (r"\bsuccessive\b", 0.5)],
    Category.NOTICE_PERIOD_TO_TERMINATE_RENEWAL: [(r"notice of (non-?renewal|its intent(ion)? not to renew)", 1.0), (r"\bdays\b.{0,40}(prior to|before) the (end|expiration|expiry)", 0.7), (r"\brenew", 0.4)],
    Category.TERMINATION_FOR_CONVENIENCE: [(r"for (its )?convenience", 1.0), (r"terminate.{0,80}(without cause|for any reason|at any time)", 1.0)],
    Category.CHANGE_OF_CONTROL: [(r"change (of|in) control", 1.0), (r"\b(merger|consolidation)\b", 0.5), (r"substantially all", 0.5)],
    Category.ANTI_ASSIGNMENT: [(r"(not|neither|no party).{0,60}\b(assign|transfer)\b", 1.0), (r"\bassign.{0,120}consent", 0.6)],
    Category.NON_COMPETE: [(r"\bnon-?compet", 1.0), (r"\bcompetes? with\b|\bcompeting\b|\bcompetitive\b", 0.6), (r"\bshall not\b.{0,80}\b(engage|sell|distribute|manufacture)", 0.5)],
    Category.CAP_ON_LIABILITY: [(r"liability.{0,200}(not exceed|limited to)", 1.0), (r"\bliable\b.{0,200}in excess of", 1.0)],
    Category.UNCAPPED_LIABILITY: [(r"(limit|limitation|cap|exclusion)s?.{0,60}(do|does|shall) not apply", 1.0), (r"unlimited liability|liability.{0,40}(unlimited|not be limited)", 1.0), (r"\bgross negligence\b", 0.5)],
}
_COMPILED = {c: [(re.compile(p, re.IGNORECASE | re.DOTALL), w) for p, w in pats] for c, pats in PATTERNS.items()}
_SENTENCE_RE = re.compile(r"[^\n].*?(?:[.;](?=\s)|(?=\n\s*\n)|\Z)", re.DOTALL)
_NUMBERING_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+)+")


def sentences(text: str) -> list[str]:
    out = []
    for m in _SENTENCE_RE.finditer(text):
        s = _NUMBERING_RE.sub("", m.group(0)).strip()
        if len(s) > 25:
            out.append(s)
    return out


def _best_for_category(sents: list[str], category: Category) -> tuple[str | None, float]:
    scored = [(sum(w for p, w in _COMPILED[category] if p.search(s)), -i) for i, s in enumerate(sents)]
    score, neg_i = max(scored, default=(0.0, 0))
    return (sents[-neg_i], score) if score >= THRESHOLD else (None, score)


def _best_for_question(sents: list[str], question: str) -> str | None:
    from rank_bm25 import BM25Okapi

    if not sents:
        return None
    scores = BM25Okapi([tokenize(s) or ["_"] for s in sents]).get_scores(tokenize(question))
    return sents[int(scores.argmax())]


def keyword_baseline(doc: Document, question: str, category: Category | None) -> Finding:
    t0 = time.perf_counter()
    sents = sentences(doc.text)
    best = _best_for_category(sents, category)[0] if category else _best_for_question(sents, question)
    answer = ModelAnswer(present=best is not None, answer=best or "No sentence matched the keyword rules.",
                         quotes=[best] if best else [], confidence="low")
    status, evidence, warnings = assess(answer, doc.text)
    return Finding(
        system="b0", contract_id=doc.doc_id, category=category, question=question, present=answer.present,
        answer=answer.answer, confidence="low", status=status, evidence=evidence, model="none",
        latency_s=round(time.perf_counter() - t0, 4), cost_usd=0.0, usage={}, llm_calls=0,
        warnings=[*doc.warnings, *warnings],
    )
