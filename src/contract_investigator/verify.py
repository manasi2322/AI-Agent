"""Stage 5a - deterministic evidence check.

Every quote the model returns must exist in the source document. We locate it
ourselves and record the character offsets; a quote that cannot be found is
marked NOT_FOUND and the finding is downgraded to UNCERTAIN. This is what makes
objective O3 (quote faithfulness >= 99%) measurable.

The LLM-based "does this quote support the claim?" review (stage 5b) is
not built yet.
"""

from __future__ import annotations

import re

from .schemas import Evidence, FindingStatus, ModelAnswer, QuoteCheck

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_ELLIPSIS_RE = re.compile(r"\s*(\.\.\.|…)\s*")


def _normalized_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs and unify quote/dash styles, keeping a map from each
    normalized character back to its index in the original text."""
    out: list[str] = []
    index_map: list[int] = []
    prev_space = False
    for i, ch in enumerate(text.translate(_QUOTE_CHARS)):
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            prev_space = True
        else:
            out.append(ch.lower())
            prev_space = False
        index_map.append(i)
    return "".join(out), index_map


def locate_quote(quote: str, source: str, _cache: dict | None = None) -> Evidence:
    quote = quote.strip()
    if not quote:
        return Evidence(text=quote, check=QuoteCheck.NOT_FOUND)

    start = source.find(quote)
    if start != -1:
        return Evidence(text=quote, start=start, end=start + len(quote), check=QuoteCheck.EXACT)

    if _cache is not None and "norm" in _cache:
        norm_src, index_map = _cache["norm"]
    else:
        norm_src, index_map = _normalized_with_map(source)
        if _cache is not None:
            _cache["norm"] = (norm_src, index_map)

    # Models sometimes elide with "..."; every piece must then appear, in order.
    pieces = [p for p in _ELLIPSIS_RE.split(quote) if p and not _ELLIPSIS_RE.fullmatch(p)]
    pos, first, last = 0, None, None
    for piece in pieces:
        norm_piece, _ = _normalized_with_map(piece.strip())
        if not norm_piece:
            continue
        idx = norm_src.find(norm_piece, pos)
        if idx == -1:
            return Evidence(text=quote, check=QuoteCheck.NOT_FOUND)
        first = idx if first is None else first
        last = idx + len(norm_piece) - 1
        pos = last + 1
    if first is None:
        return Evidence(text=quote, check=QuoteCheck.NOT_FOUND)
    return Evidence(text=quote, start=index_map[first], end=index_map[last] + 1, check=QuoteCheck.NORMALIZED)


def verify_quotes(quotes: list[str], source: str) -> list[Evidence]:
    cache: dict = {}
    return [locate_quote(q, source, cache) for q in quotes]


def assess(answer: ModelAnswer, source: str) -> tuple[FindingStatus, list[Evidence], list[str]]:
    """Check an answer's evidence. Every system (agent, B1, B0) goes through this function."""
    evidence = verify_quotes(answer.quotes, source)
    failed = sum(e.check == QuoteCheck.NOT_FOUND for e in evidence)
    if not answer.present:
        return FindingStatus.ABSENT, evidence, ["answer_absent_but_quotes_given"] if evidence else []
    if not evidence:
        return FindingStatus.UNCERTAIN, evidence, ["present_without_evidence"]
    if failed:
        return FindingStatus.UNCERTAIN, evidence, [f"{failed}_of_{len(evidence)}_quotes_not_found_in_source"]
    return FindingStatus.VERIFIED, evidence, []
