# 03 — Proposed Approach

## One-line summary

A **Contract Investigator agent**: Claude searches a contract with retrieval tools, follows cross-references and defined terms, and submits structured findings. A **verifier stage** then rejects any finding whose evidence is not verbatim in the source or does not support the claim.

## Pipeline

```
contract (.txt/.pdf)
   │
   ▼
[1] Ingest & validate ──► reject: empty, too large, non-text, unsupported encoding
   │                      flag:   suspected prompt-injection text
   ▼
[2] Section-aware chunking (keeps headings, section numbers, char offsets)
   │
   ▼
[3] Hybrid index: BM25 (keyword) + local embeddings (semantic)
   │
   ▼
[4] Investigator agent (Claude, tool use)
      tools: search_contract(query) · read_section(id) · lookup_definition(term)
             · submit_finding(category, present, answer, quotes[], confidence)
   │
   ▼
[5] Verifier
      a) deterministic: each quote must match the source exactly at its offsets
      b) LLM review: does the quote actually support the claim?
      on failure → one retry with feedback, otherwise downgrade to "uncertain"
   │
   ▼
[6] Output: JSON (schema-validated) + Markdown review report
      + JSONL logs: tokens, cost, latency, tool calls, errors
```

## Why this is more than a basic chatbot

| Basic chatbot | This project |
|---|---|
| One prompt, one answer | Multi-step tool loop: search, read, follow references, verify |
| Free-text output | Strict JSON schema; every claim carries quotes and character offsets |
| "Trust me" answers | Deterministic quote check plus an LLM reviewer; unverifiable answers are downgraded |
| No notion of "not found" | Absence is an explicit, measured answer (O4) |
| Document text can steer the model | Document is treated as data; injection detection; a red-team test set (O8) |
| Not measured | Labelled test set, cost and latency logging, comparison with two baselines |

## Technology choices (initial; finalised in the technical design phase)

| Concern | Choice | Reason |
|---|---|---|
| Language | Python 3.11+ | Best ecosystem for retrieval and evaluation |
| LLM | Claude Opus 5.5 (`claude-opus-5-5`) via the Anthropic Python SDK | Strong long-document reasoning and tool use; $4 / $20 per million input/output tokens |
| Agent loop | Messages API with a hand-written tool loop | Retrieval index, logging and per-step metrics stay local and fully inspectable. Anthropic's hosted Managed Agents was considered; a local loop makes latency and cost attribution easier to measure for this experiment |
| Structured output | Strict tool schemas (`strict: true`) and Pydantic validation | Reliable machine-checkable output (O7) |
| Keyword retrieval | `rank-bm25` | Simple, fast, strong for legal terms |
| Semantic retrieval | Local `sentence-transformers` model | Free, offline, no extra API |
| PDF text | `pypdf` | Text-based PDFs only (scanned PDFs are out of scope) |
| Logging | Structured JSONL | Feeds the latency and cost metrics directly |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Retrieval misses a clause → false "absent" | Hybrid retrieval; the agent must try several phrasings before declaring absence; measured by O4 and evidence recall |
| Agent loops too long → latency and cost overrun | Cap on tool calls per question; effort setting tuned on the dev set |
| CUAD labels are span-level and sometimes inconsistent | Report span overlap rather than exact match; manually audit disagreements |
| Overfitting prompts to the test set | Separate dev split for tuning; test split used only for final numbers |
