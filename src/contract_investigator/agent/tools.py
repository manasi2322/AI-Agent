"""Tool definitions for the investigator agent (see docs/04-technical-design.md §4).

All tools use `strict: true`, so the API guarantees inputs match the schema. Claude Opus 5.5
does not accept forced tool_choice ("any"/"tool"), so the loop runs with tool_choice "auto",
the prompt tells the agent to finish with submit_finding, and the loop re-prompts once if
it ends without one.
"""

from __future__ import annotations

SEARCH_CONTRACT = {
    "name": "search_contract",
    "description": (
        "Hybrid keyword + semantic search over the sections of the contract under review. "
        "Returns up to k passages, each with a chunk_id, its section number and heading, "
        "a score, and the passage text. Use several different phrasings before concluding "
        "a clause is absent: contracts word the same idea in many ways."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words or a phrase to search for."},
            "k": {"type": "integer", "enum": [3, 5, 8], "description": "Number of passages to return."},
        },
        "required": ["query", "k"],
        "additionalProperties": False,
    },
}

READ_SECTION = {
    "name": "read_section",
    "description": (
        "Return the full text of one section, by chunk_id from search results or by section "
        "number as written in the contract (e.g. '9.2'). Use it to follow cross-references "
        "such as 'subject to Section 9.2'."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"ref": {"type": "string", "description": "A chunk_id or a section number."}},
        "required": ["ref"],
        "additionalProperties": False,
    },
}

LOOKUP_DEFINITION = {
    "name": "lookup_definition",
    "description": (
        "Return the contract's own definition of a capitalised defined term (e.g. "
        "'Change of Control', 'Excluded Claims'), or say that it is not defined."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"term": {"type": "string"}},
        "required": ["term"],
        "additionalProperties": False,
    },
}

SUBMIT_FINDING = {
    "name": "submit_finding",
    "description": (
        "Submit your final answer, on its own, once you have finished searching. Every quote must "
        "be copied verbatim from text returned by the other tools. If a quote is not found in "
        "the source, the result says which one and you can resubmit once."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "present": {"type": "boolean", "description": "True if the contract contains the clause or answer."},
            "answer": {"type": "string", "description": "One to three plain-English sentences."},
            "quotes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Verbatim sentences or clauses. Empty when present is false.",
            },
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        "required": ["present", "answer", "quotes", "confidence"],
        "additionalProperties": False,
    },
}

TOOLS = [SEARCH_CONTRACT, READ_SECTION, LOOKUP_DEFINITION, SUBMIT_FINDING]
