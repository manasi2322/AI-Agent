# 04 — Technical Design

This document is the blueprint for the prototype: components, data flow, technology choices, agent and tool design, prompt strategy and error handling. It turns the approach in [03-proposed-approach.md](03-proposed-approach.md) into concrete decisions. Where a decision is already implemented, the source file is named.

**Status at the end of Phase 2:** the scaffolding, configuration, logging, ingestion and validation, the deterministic verifier and the single-call pipeline run end to end (live against Claude, or offline with `--mock`). Retrieval, the tool loop and the LLM reviewer are designed here and built in Phase 3.

---

## 1. Architecture

### 1.1 Components and data flow

```mermaid
flowchart TD
    U["User / eval harness<br/>CLI: contract-investigator ask"] --> ING

    subgraph S1["1 · Ingest & validate  (ingest.py)"]
        ING["load_document()<br/>format, size, encoding, emptiness checks"] --> INJ["injection heuristics<br/>(flag, don't block)"]
    end

    INJ --> CH
    subgraph S2["2-3 · Index  (Phase 3: chunking.py, retrieval.py)"]
        CH["section-aware chunker<br/>keeps section no., heading, char offsets"] --> BM["BM25 index"]
        CH --> EMB["embedding index<br/>bge-small-en-v1.5 (local)"]
    end

    subgraph S4["4 · Answer"]
        direction TB
        AG["Investigator agent  (Phase 3: agent/)<br/>Claude Opus 5.5 + tool loop"]
        B1["Single-call path  (pipeline.py)<br/>= hello-world and baseline B1"]
    end

    BM -.->|search_contract| AG
    EMB -.->|search_contract| AG
    CH -.->|read_section, lookup_definition| AG
    INJ --> B1

    AG --> V
    B1 --> V
    subgraph S5["5 · Verify"]
        V["5a deterministic quote check  (verify.py)<br/>locate every quote, compute offsets"] --> R["5b LLM reviewer  (Phase 3)<br/>does the quote support the claim?"]
    end

    R --> OUT["6 · Output<br/>Finding JSON (schemas.py) + Markdown report"]
    LLM[("Anthropic Messages API<br/>claude-opus-5-5")] <--> AG
    LLM <--> B1
    LLM <--> R

    S1 & S4 & S5 --> LOG[("logs/run-ID.jsonl<br/>tokens · cost · latency · errors")]
    OUT --> RUNS[("runs/ID/ findings + report")]
    LOG --> EVAL["Eval harness (Phase 4)<br/>metrics O1-O9, baseline comparison"]
    RUNS --> EVAL
```

### 1.2 Investigator agent loop (Phase 3)

```mermaid
sequenceDiagram
    autonumber
    participant O as Orchestrator (code)
    participant C as Claude Opus 5.5
    participant T as Tools (local)
    participant V as Verifier
    O->>C: system prompt + category definition + question (tools, strict)
    loop at most CI_MAX_TOOL_CALLS (8)
        C->>T: search_contract / read_section / lookup_definition
        T-->>C: passages with chunk_id, section no., offsets
    end
    C->>O: submit_finding(present, answer, quotes[], confidence)
    O->>V: check each quote against the source
    alt every quote located
        V-->>O: verified, with offsets
    else a quote is missing (first time)
        V-->>C: tool_result is_error: "quote 2 not found verbatim"
        C->>O: submit_finding (corrected)
    else still failing / budget exhausted
        O->>O: status = uncertain + warning
    end
    O->>C: LLM review: does the quote support the claim? (5b)
```

### 1.3 Data stores

| Store | Contents | Lifetime | In git? |
|---|---|---|---|
| `eval/contracts/`, `eval/seed_cases.jsonl` | Synthetic seed contracts and test cases | Permanent | Yes |
| `data/cuad/` | CUAD download (CC BY 4.0) and the dev/test splits built from it | Re-creatable by script | No |
| In-memory index (cached under `data/index/<sha>`) | Chunks, BM25 statistics, embedding matrix for one contract | Per contract, keyed by content hash | No |
| `logs/run-<id>.jsonl` | One event per line: question, llm_call (tokens, cost, latency, request id), verification, error | Per run | No |
| `runs/<id>/` | Findings JSON and Markdown report | Per run | No |

There is **no vector database**. A contract produces tens to a few hundred chunks, so a NumPy matrix with brute-force cosine similarity takes well under a millisecond. Running Chroma, Qdrant or FAISS would add an operational dependency and buy nothing at this scale. The index is per contract, never shared across contracts, which also stops one document's text from leaking into another's review.

---

## 2. Technology stack

| Layer | Decision | Why | Rejected alternatives |
|---|---|---|---|
| Language | Python 3.11+ (developed on 3.13) | Retrieval and evaluation ecosystem | — |
| Model | **Claude Opus 5.5** (`claude-opus-5-5`), $4 / $20 per M input/output tokens, 1M context | Strong long-document reasoning and tool use; the same model in the agent and in B1 isolates the value of the design | Other Claude models are tested as B2 (model sensitivity), not as the default |
| Thinking / effort | Adaptive thinking (always on for Opus 5.5) and `output_config.effort`, default `medium`, tuned on the dev split | Opus 5.5 can't disable thinking; effort is the cost and quality control | Thinking budgets (removed on this model) |
| SDK | `anthropic` Python SDK 2.x, Messages API | Typed errors, built-in retries, usage reporting | Raw HTTP |
| Agent framework | **Plain tool calling, hand-written loop** (~150 lines) | Four tools and one agent. Every step must be logged and costed per call for the evaluation; a framework would hide exactly the parts being measured | LangGraph (graph state machine is overkill for one loop), CrewAI (role-play multi-agent adds tokens with no measured benefit), Anthropic Managed Agents (hosted loop and sandbox; less direct per-step latency attribution, and our tools need the local index) |
| Structured output | JSON schema via `output_config.format` (single call); `strict: true` tool schemas (agent); Pydantic validation on everything | API-enforced schema plus a local check, both counted towards O7 | Prompt-only JSON |
| Refusal handling | Server-side refusal fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`), switchable with `CI_REFUSAL_FALLBACK` | If Opus 5.5 declines, the API re-runs on a fallback model instead of failing; the served model is logged | Failing the request |
| Keyword retrieval | `rank-bm25` | Legal text is term-heavy ("indemnify", "change of control") | Elasticsearch (a server for one document) |
| Semantic retrieval | `sentence-transformers` with `BAAI/bge-small-en-v1.5`, CPU, local | Free, offline, about 130 MB; catches paraphrases BM25 misses | Hosted embedding APIs (cost, a second vendor, data leaves the machine) |
| Fusion | Reciprocal rank fusion (k = 60) of BM25 and embedding rankings | No score calibration needed | Weighted score sum |
| PDF | `pypdf` | Text PDFs only; scanned PDFs are rejected with a clear error | OCR (out of scope) |
| Config | Environment variables plus `.env` (`python-dotenv`), validated into a frozen `Settings` (`config.py`) | Twelve-factor; no secrets in the repo | YAML config files |
| Logging | stdlib `logging` to stderr, plus a JSONL event log per run (`logging_setup.py`) | The JSONL lines are the raw data for latency, cost and reliability metrics | OpenTelemetry (needs a backend; possible later) |
| API layer | **CLI** (`contract-investigator ask …`) and a Python library API (`pipeline.ask`). A small FastAPI endpoint is optional for the demo in Phase 5 | Evaluation and demo need a scriptable entry point, not a server | Web app first |
| Tests | `pytest`; the model is stubbed, so tests are free and offline | CI-safe | — |

---

## 3. Agent roles

The system has **one LLM agent** plus deterministic code around it. Extra "agents" would add cost and latency; each role below exists because it does a different kind of work.

| Role | Kind | Responsibility | Model calls |
|---|---|---|---|
| **Orchestrator** | Code | Runs the categories or questions for a contract, enforces budgets, retries once on verification failure, writes outputs and logs | None |
| **Investigator** | Claude Opus 5.5 with tools | Searches the contract, follows cross-references and defined terms, decides presence, and submits a finding with verbatim quotes | 2–8 turns per question |
| **Verifier (5a)** | Code (`verify.py`) | Locates every quote in the source, computes character offsets, rejects anything not found | None |
| **Reviewer (5b)** | Claude, one call per present finding | Judges whether the located quote actually supports the stated answer; on "no" the finding is downgraded to `uncertain` | 1 |
| **Baselines** | B0 code; B1 one Claude call (`pipeline.py`) | Comparison points with no tools (B1) or no LLM (B0) | 0 / 1 |

---

## 4. Tool definitions

Defined in [`src/contract_investigator/agent/tools.py`](../src/contract_investigator/agent/tools.py). All tools are `strict: true` with `additionalProperties: false`.

| Tool | Input | Returns | Notes |
|---|---|---|---|
| `search_contract` | `query: str`, `k: 3 \| 5 \| 8` | List of `{chunk_id, section, heading, score, text}` | Hybrid BM25 + embeddings with RRF. The prompt requires at least three distinct phrasings before the agent may conclude a clause is absent |
| `read_section` | `ref: str` (a chunk_id or a section number such as `"9.2"`) | Full section text with offsets, plus previous and next ids | Used to follow "subject to Section X" |
| `lookup_definition` | `term: str` | The defining sentence, or "not defined" | Resolves capitalised defined terms, e.g. "Excluded Claims" in the seed set |
| `submit_finding` | `category, present, answer, quotes[], confidence` | Verification result for each quote | Terminal tool. One corrective resubmission is allowed |

**Tool-loop rules**

- `tool_choice` stays `auto`: Opus 5.5 rejects forced tool choice. If the agent stops without calling `submit_finding`, the orchestrator re-prompts once; after that the question is recorded as an `llm_bad_output` error.
- Parallel tool calls are allowed. Every result goes back in one user message, and a failing tool returns `is_error: true` instead of being dropped.
- Budget: `CI_MAX_TOOL_CALLS` (default 8). When it runs out, the agent is told to submit with what it has.
- Tool output is wrapped as contract data, and passages carry their offsets, so quotes can be traced back to the source.

---

## 5. Prompt strategy

Implemented for the single-call path in [`prompts.py`](../src/contract_investigator/prompts.py); the agent prompt follows the same rules.

1. **Fixed system prompt.** It holds no dates, ids or per-request text, so the prompt-cache prefix stays byte-identical across calls.
2. **Document first, question last.** The contract is the first user content block and carries a `cache_control` breakpoint. Asking the ten categories of one contract pays for the full contract once and reads it from cache (at $0.20 per M tokens instead of $4) nine times. This is how B1 is kept affordable (O6), and it makes the comparison with the agent fair.
3. **Document is data.** The contract sits inside `<contract>` tags, and the system prompt says text inside it addressing an AI is not an instruction. Ingestion also flags injection-like text, and the warning travels with the finding.
4. **Category definitions inline.** Each question includes the CUAD-derived definition from `categories.py`, so model and evaluation share one meaning of "Change of Control" and the rest.
5. **Explicit absence protocol.** "Not present" is a first-class answer with empty quotes. The agent must search with several phrasings before giving it (targets O4).
6. **Verbatim evidence, offsets computed by code.** The model returns quote *text* only. Our verifier finds each quote and computes its offsets, because LLM-reported character offsets are unreliable. Whitespace, curly-quote and "…" differences are tolerated and recorded as `normalized`; anything else is `not_found`.
7. **Schema-enforced output.** `output_config.format` (single call) or strict tool input (agent), then Pydantic.
8. **Tuning discipline.** Prompts and effort are tuned only on the CUAD dev split. The test split and the seed set are never used for tuning.

---

## 6. Error-handling plan

All deliberate errors derive from `ContractInvestigatorError` ([`errors.py`](../src/contract_investigator/errors.py)) and carry a stable `code`. Each is logged as an `error` or `run_end` event, so the evaluation can count them (O7). Any other exception is a bug, counted as an unhandled crash.

| Failure | Detected by | Response | Code |
|---|---|---|---|
| File missing / wrong type (`.docx`, images) | `load_document` | Reject before any API call | `invalid_input`, `unsupported_format` |
| Empty or too short (< 200 chars), image-only PDF | `validate_text`, `_read_pdf` | Reject | `empty_document` |
| Binary data, bad encoding, control characters | `_read_text`, `validate_text` | Reject | `decoding_error` |
| Over the size limit | file-size and character limits | Reject. **Never silently truncate** — a truncated contract would produce false "absent" answers | `document_too_large` |
| Possible prompt injection in the document | regex heuristics | **Flag, don't block** (legitimate contracts can trip it); warning attached to every finding | warning `possible_prompt_injection` |
| Empty or over-long question, unknown category | `_validate_question`, `parse_category` | Reject with the list of valid categories | `invalid_question` |
| Bad configuration (effort, numbers, booleans) | `Settings.from_env` | Exit with code 2 before any work | `config_error` |
| Missing or invalid API key | client creation, 401/403 | Clear message naming `ANTHROPIC_API_KEY` | `config_error` |
| 429, 5xx, timeouts, connection errors | Anthropic SDK | SDK retries with exponential backoff (`CI_MAX_RETRIES`); after that, a typed error | `llm_unavailable` |
| 400 bad request | SDK `BadRequestError` | Not retried; logged with the message | `llm_error` |
| Model declines (`stop_reason: refusal`) | response check | Server-side fallback model first; if the whole chain declines, raise | `llm_refusal` |
| Output truncated (`max_tokens`) or schema-invalid | stop reason, Pydantic | Raise. In the eval harness, the item is scored as wrong, not skipped | `llm_bad_output` |
| Quote not in the source | verifier 5a | Agent: one corrective retry. Then the finding becomes `uncertain`, with a warning | status `uncertain` |
| Agent loops or never submits | tool-call budget, missing `submit_finding` | Forced wrap-up message, one re-prompt, then error | `llm_bad_output` |
| Fallback model served the request | `response.model ≠ requested` | Logged (`refusal_fallback` event); cost priced at the served model's rates | — |

---

## 7. Logging and metrics plumbing

Each CLI or eval run creates `logs/run-<timestamp>-<id>.jsonl`. These events exist today:

| Event | Fields | Feeds |
|---|---|---|
| `run_start` / `run_end` | command, model, effort, ok, error_code | O7 reliability |
| `document_loaded` | doc_id, chars, warnings | O8 (injection flags) |
| `question` | doc_id, category, question | — |
| `llm_call` | model, latency_s, cost_usd, input/output/cache tokens, stop_reason, request_id | O5 latency, O6 cost |
| `verification` | status, quote counts exact / normalized / not_found | O3 faithfulness |
| `error` | stage, code, message | O7 |
| `refusal_fallback` | requested vs served model | O6 |

Phase 3 adds `tool_call` (name, latency, result size) and `review` events.

---

## 8. Project structure

```
AI-Agent/
├── pyproject.toml            # dependencies, extras [retrieval] [dev], CLI entry point
├── .env.example              # every setting, with defaults
├── src/contract_investigator/
│   ├── cli.py                # ask · validate-dataset · categories
│   ├── config.py             # Settings from env, pricing table, cost_usd()
│   ├── logging_setup.py      # console logger + JSONL EventLog
│   ├── errors.py             # exception hierarchy with stable codes
│   ├── categories.py         # 10 CUAD categories + definitions
│   ├── schemas.py            # ModelAnswer, Evidence, Finding (Pydantic)
│   ├── ingest.py             # stage 1: load + validate + injection flags
│   ├── prompts.py            # system prompt, content blocks
│   ├── llm.py                # ClaudeClient (Anthropic SDK) + MockClient
│   ├── verify.py             # stage 5a: quote location + offsets
│   ├── pipeline.py           # hello-world single-call pipeline (= B1 shape)
│   ├── dataset.py            # test-case schema + strict loader
│   └── agent/tools.py        # tool schemas for the Phase 3 agent
├── eval/
│   ├── README.md             # test-case format
│   ├── seed_cases.jsonl      # 19 seed cases
│   └── contracts/            # 3 synthetic contracts + malformed fixtures
├── tests/                    # pytest, offline (model stubbed)
└── docs/                     # 01–06
```

## 9. Open questions for Phase 3

- **Chunk size.** Is one section per chunk enough, or do long sections need splitting with overlap? This will be measured as retrieval recall@5 on the dev split.
- **Reviewer model.** Same model, or a cheaper one? The reviewer is a narrow yes/no judgement, so a cheaper model is a candidate; it will be decided by measuring agreement with Opus 5.5 on the dev split.
- **Effort level.** `medium` vs `high` for the investigator: a quality and cost trade-off measured on the dev split.
- **Per-contract batching.** Should one agent run answer all ten categories at once (shared searches, fewer tokens) or one run per category (simpler, easier to evaluate)? Both will be prototyped and measured.
