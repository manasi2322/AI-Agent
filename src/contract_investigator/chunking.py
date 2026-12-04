"""Stage 2 - split a contract into section-aware chunks.

Chunks are contiguous and cover the whole document, so every chunk satisfies
`doc_text[c.start:c.end] == c.text` and no clause can fall between two chunks.
A numbered clause ("4.2 Thereafter, ...") starts a new chunk. A bare heading
("4. TERM AND RENEWAL") is kept with the clause that follows it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHUNK_CHARS = 1800

# "4.2 Text", "4. TEXT", "4) Text", "Section 4.2. Text", "ARTICLE IV - TEXT". The text must
# start with a capital, quote or bracket, so a wrapped line such as "12.5 percent" or
# "Section 9.2 shall apply" does not start a section.
_SECTION_RE = re.compile(
    r"""^[ \t]*(?:
        (?:ARTICLE|Article|SECTION|Section)[ \t]+(?P<named>\d{1,3}(?:\.\d{1,3})*|[IVXLC]+)[.):]?
      | (?P<dotted>\d{1,3}(?:\.\d{1,3})+)[.)]?
      | (?P<single>\d{1,3})[.)]
    )(?:[ \t]*[-–—:][ \t]*|[ \t]+|[ \t]*$)(?P<rest>$|["“(\[A-Z].*$)""",
    re.VERBOSE,
)
_RUN_IN_HEADING_RE = re.compile(r"([A-Z][A-Za-z ,&/'\-]{2,50})\.\s")  # "3. Term. The hosting period ..."
_UNNUMBERED_HEADING_RE = re.compile(r"^[ \t]*[A-Z][A-Z0-9 ,;&/'\-]{3,70}[ \t]*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    section: str  # "4.2", "IV", or "" for text outside any numbered section
    heading: str  # nearest heading above, e.g. "TERM AND RENEWAL"
    start: int
    end: int
    text: str


def _split_points(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cut an over-long span at paragraph, then sentence, then word boundaries."""
    spans = []
    while end - start > limit:
        window = text[start : start + limit]
        cut = -1
        for sep in ("\n\n", ". ", "; ", "\n", " "):
            pos = window.rfind(sep)
            if pos > limit // 3:
                cut = pos + len(sep)
                break
        cut = cut if cut > 0 else limit
        spans.append((start, start + cut))
        start += cut
    spans.append((start, end))
    return spans


def chunk_document(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    # 1. Find where sections and headings begin.
    starts: list[tuple[int, str, str]] = [(0, "", "")]  # (offset, section, heading)
    heading, heading_only_at = "", None
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n")
        m = _SECTION_RE.match(body)
        section = (m["named"] or m["dotted"] or m["single"]) if m else ""
        rest = m["rest"].strip() if m else ""
        # A heading has no sentence punctuation and is short.
        is_heading = (bool(m) and len(rest) <= 70 and not rest.endswith((".", ";", ":", ","))) or (
            not m and bool(_UNNUMBERED_HEADING_RE.match(body))
        )
        if m or is_heading:
            if is_heading:
                heading = rest if m else body.strip()
            elif m["single"] and (run_in := _RUN_IN_HEADING_RE.match(rest)):
                heading = run_in[1]
            at = offset
            if heading_only_at is not None:  # nothing but a heading since then: merge into it
                at = heading_only_at
                starts.pop()
            if at == 0:
                starts = []
            starts.append((at, section, heading))
            heading_only_at = at if is_heading else None
        elif body.strip():
            heading_only_at = None
        offset += len(line)

    # 2. Turn boundaries into chunks, splitting any that are too long.
    chunks: list[Chunk] = []
    for i, (start, section, head) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        for s, e in _split_points(text, start, end, max_chars):
            if text[s:e].strip() or not chunks:
                chunks.append(Chunk(f"c{len(chunks):03d}", section, head, s, e, text[s:e]))
    return chunks


def sections_matching(chunks: list[Chunk], ref: str) -> list[Chunk]:
    """Chunks for a chunk_id or a section number. "4" also returns 4.1, 4.2, ..."""
    ref = ref.strip()
    by_id = [c for c in chunks if c.chunk_id == ref.lower()]
    if by_id:
        return by_id
    number = re.sub(r"^(section|article|clause|§)\s*", "", ref, flags=re.IGNORECASE)
    number = re.sub(r"(\([a-z0-9]+\))+$", "", number.strip(), flags=re.IGNORECASE).rstrip(".")  # 1.3(a) -> 1.3
    if not number:
        return []
    return [c for c in chunks if c.section.lower() == number.lower() or c.section.startswith(number + ".")]


def find_definition(chunks: list[Chunk], term: str) -> Chunk | None:
    """The chunk that defines a term: `"Term" means ...`, else `(the "Term")`."""
    term = term.strip().strip("\"'“”")
    if not term:
        return None
    variants = [term] + ([term[:-1]] if term.lower().endswith("s") else [term + "s"])
    for variant in variants:
        quoted = rf"[\"“]{re.escape(variant)}[\"”]"
        for pattern in (
            rf"{quoted}\s+(?:shall\s+)?(?:means?|has the meaning|refers to|includes?)\b",
            rf"\([^()]{{0,60}}{quoted}[^()]{{0,60}}\)",
        ):
            for c in chunks:
                if re.search(pattern, c.text, re.IGNORECASE):
                    return c
    return None
