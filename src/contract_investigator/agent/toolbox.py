"""Handlers for the agent's read-only tools, bound to one contract's index."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..chunking import Chunk, find_definition, sections_matching
from ..retrieval import ContractIndex, tokenize

MAX_SECTION_CHARS = 12_000


@dataclass
class ToolOutput:
    content: str
    is_error: bool = False
    sections: list[str] = field(default_factory=list)


def _error(message: str) -> ToolOutput:
    return ToolOutput(message, is_error=True)


def _passage(c: Chunk, **extra) -> dict:
    return {"chunk_id": c.chunk_id, "section": c.section, "heading": c.heading, **extra, "text": c.text.strip()}


def _text_arg(args: dict, name: str) -> str | None:
    value = args.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


class Toolbox:
    def __init__(self, index: ContractIndex):
        self.index = index
        self.searches: set[tuple[str, ...]] = set()  # distinct phrasings, for the absence rule

    def outline(self) -> str:
        lines: list[str] = []
        for c in self.index.chunks:
            top = c.section.split(".")[0]
            line = f"{top}. {c.heading}" if top and c.heading else c.heading or (f"Section {top}" if top else "")
            if line and line not in lines:
                lines.append(line)
        return "\n".join(lines[:150]) or "(no headings found)"

    def run(self, name: str, args: dict) -> ToolOutput:
        handler = {"search_contract": self._search, "read_section": self._read,
                   "lookup_definition": self._define}.get(name)
        return handler(args) if handler else _error(f"Unknown tool {name!r}")

    def _search(self, args: dict) -> ToolOutput:
        query, k = _text_arg(args, "query"), args.get("k", 5)
        if query is None or not isinstance(k, int) or not 1 <= k <= 8:
            return _error("search_contract needs a non-empty query and k of 3, 5 or 8")
        self.searches.add(tuple(sorted(set(tokenize(query)))))
        hits = self.index.search(query, k)
        if not hits:
            return ToolOutput("No passage matched. Try different wording.")
        return ToolOutput(json.dumps([_passage(h.chunk, score=h.score) for h in hits], ensure_ascii=False),
                          sections=[h.chunk.section or h.chunk.chunk_id for h in hits])

    def _read(self, args: dict) -> ToolOutput:
        ref = _text_arg(args, "ref")
        chunks = sections_matching(self.index.chunks, ref) if ref else []
        if not chunks:
            return _error(f"No section {ref!r}. Use a chunk_id from search results or a number from the outline.")
        shown, used = [], 0
        for c in chunks:
            if shown and used + len(c.text) > MAX_SECTION_CHARS:
                break
            shown.append(c)
            used += len(c.text)
        payload: dict = {"passages": [_passage(c) for c in shown]}
        if len(shown) < len(chunks):  # say so, rather than silently cutting the section short
            payload["not_shown"] = [c.chunk_id for c in chunks[len(shown):]]
        return ToolOutput(json.dumps(payload, ensure_ascii=False), sections=[c.section or c.chunk_id for c in shown])

    def _define(self, args: dict) -> ToolOutput:
        term = _text_arg(args, "term")
        if term is None:
            return _error("lookup_definition needs a non-empty term")
        c = find_definition(self.index.chunks, term)
        if c is None:
            return ToolOutput(f"{term!r} is not defined in this contract.")
        return ToolOutput(json.dumps(_passage(c), ensure_ascii=False), sections=[c.section or c.chunk_id])
