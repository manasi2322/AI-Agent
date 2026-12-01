# AI Agent — Contract Investigator

An AI agent that reviews commercial contracts, finds high-risk clauses (auto-renewal, liability caps, change of control, non-compete…), and backs every finding with **verbatim, offset-checked evidence**. It is evaluated against expert labels from the CUAD dataset and compared with simpler baselines.

> **Status:** Phase 2 of 5 — technical design and scaffolding ✅ · the single-call pipeline runs end to end

## Problem

Small teams sign vendor and licensing contracts without in-house counsel. Missing a renewal deadline or an uncapped-liability clause is expensive, and manual review is slow. The language is varied, answers are spread across sections, and every claim has to be checkable. That makes this a fit for a **tool-using, self-verifying agent** rather than a chatbot.
→ Full statement: [docs/01-problem-statement.md](docs/01-problem-statement.md)

## Objectives (headline)

| Metric | Target |
|---|---|
| Clause-presence F1 (10 categories) | ≥ 0.85 |
| Evidence recall (quote overlaps gold span) | ≥ 80% |
| Quote faithfulness (verbatim in source) | ≥ 99% |
| False-positive rate on absent clauses | ≤ 10% |
| Latency per question p50 / p95 | < 8 s / < 15 s |
| Cost per question / per full review | < $0.05 / < $0.50 |
| Prompt-injection resistance | ≥ 90% |
| Gain over the single-call baseline | ≥ +5 F1 points |

## Approach

Ingest & validate → section-aware chunking → hybrid BM25 + embedding retrieval → **Claude investigator agent** (search, read section, look up definition, submit finding) → **verifier** (exact quote check + LLM review) → JSON + Markdown report, with JSONL cost and latency logs.
→ [docs/03-proposed-approach.md](docs/03-proposed-approach.md) · architecture, stack, tools, prompts and error handling: [docs/04-technical-design.md](docs/04-technical-design.md)

## Baselines

- **B0:** keyword/BM25 rules (no LLM)
- **B1 (primary):** a single Claude call with the full contract, with no tools and no verifier

→ [docs/05-baseline-and-evaluation-plan.md](docs/05-baseline-and-evaluation-plan.md)

## Documentation

| Doc | Status |
|---|---|
| [01 — Problem statement & objectives](docs/01-problem-statement.md) | ✅ |
| [02 — Research on existing solutions](docs/02-research.md) | ✅ |
| [03 — Proposed approach](docs/03-proposed-approach.md) | ✅ |
| [04 — Technical design (architecture, stack, agents, tools, prompts, errors)](docs/04-technical-design.md) | ✅ |
| [Test dataset format & seed cases](eval/README.md) | ✅ seed (19 cases) |
| [05 — Baselines & evaluation plan](docs/05-baseline-and-evaluation-plan.md) | ✅ |
| 06 — Results & limitations | ⏳ Phase 4 |

## Roadmap

- [x] **Phase 1 — Problem definition & research**
- [x] **Phase 2 — Technical design & scaffolding** (design doc, config, logging, validation, verifier, hello-world pipeline, 19 seed test cases, 37 tests)
- [ ] Phase 3 — Prototype (ingestion, retrieval, agent, verifier, validation, logging)
- [ ] Phase 4 — Test dataset, evaluation, baseline comparison
- [ ] Phase 5 — Documentation & demo

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core + pytest
# pip install -e ".[retrieval]"    # Phase 3: BM25 + local embeddings
cp .env.example .env               # then set ANTHROPIC_API_KEY (not needed for --mock)
```

Every setting (model, effort, limits, log directory) is an environment variable; see [.env.example](.env.example).

## Usage

```bash
# Live: one structured Claude call, quotes verified against the source
contract-investigator ask eval/contracts/saas_subscription_agreement.txt --category "Renewal Term"
contract-investigator ask eval/contracts/distribution_agreement.txt \
    --question "What is the most the Supplier could have to pay for a claim?"

# Offline: the same pipeline with a deterministic mock model (no key, $0)
contract-investigator ask eval/contracts/saas_subscription_agreement.txt -c governing-law --mock

contract-investigator categories             # list the 10 clause categories
contract-investigator validate-dataset       # check eval/seed_cases.jsonl
pytest                                       # offline test suite (model stubbed)
```

The output is a `Finding` JSON: `present`, `answer`, `status` (`verified` / `absent` / `uncertain`), and `evidence` (each quote with `start`/`end` offsets and `exact` / `normalized` / `not_found`), plus model, latency, cost and token usage. Each run also writes `logs/run-<id>.jsonl`.

## Repository structure

```
AI-Agent/
├── pyproject.toml / .env.example
├── src/contract_investigator/   # cli, config, logging, ingest, llm, prompts, verify, pipeline, dataset, agent/
├── eval/                        # seed_cases.jsonl, synthetic contracts, malformed fixtures, format doc
├── tests/                       # pytest, offline
└── docs/                        # problem, research, approach, design, evaluation
```

## Data & licence notes

Evaluation uses the [CUAD dataset](https://www.atticusprojectai.org/cuad) (CC BY 4.0). It is downloaded by script and not committed to this repo. This tool is a first-pass review aid, **not legal advice**.
