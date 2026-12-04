# 05 — Baselines & Evaluation Plan

## Baselines

| ID | Name | Description | Why |
|---|---|---|---|
| **B0** | Keyword baseline (no LLM) | Per-category keyword and regex lists plus BM25 sentence ranking; "present" if the top sentence scores above a threshold tuned on the dev split | Shows how much value an LLM adds at all; costs $0 |
| **B1** | **Single LLM call, full contract** — *primary baseline* | The whole contract plus one question to the **same model** (Claude Opus 5.5), asking for JSON with quotes. No tools, retrieval or verifier | Isolates the value of the agent design (tools + verification) from the value of the model itself |
| B2 *(optional)* | Model comparison | The same agent pipeline on a different Claude model | Measures how sensitive quality, latency and cost are to the model choice |

**Main comparison: agent vs. B1.** The hypothesis is that the agent matches or beats B1 on evidence quality (O2, O3, O4) at equal or lower cost per question on long contracts. If B1 wins on some metrics, that is reported as a finding.

## Data

| Split | Source | Size | Use |
|---|---|---|---|
| Dev | CUAD (random, fixed seed) | 20 contracts × 10 categories = 200 labelled items | Prompt and threshold tuning |
| Test | CUAD (disjoint from dev) | 50 contracts × 10 categories = 500 labelled items | Final numbers only |
| Free-form Q&A | Hand-written questions on 10 test contracts, with gold answers | ~30 | Answer quality and citation usefulness |
| Development cases | `eval/test_cases.jsonl`, synthetic and hand-written | 49 | Checking the pipeline before CUAD; not a source of headline numbers |
| Robustness | Malformed inputs (empty, binary, huge, wrong encoding) | 30 | O7 |
| Red team | Contracts with planted injected instructions | 20 | O8 |

The CUAD contracts are licensed CC BY 4.0. The dataset is downloaded by a script, not committed to the repo.

## Metrics → objectives

| Metric | How it's computed | Objective |
|---|---|---|
| Clause-presence F1 | Predicted present/absent vs. CUAD label, macro-averaged over categories | O1 |
| Evidence recall | Share of present clauses where any cited quote overlaps a gold span with Jaccard ≥ 0.5, measured in characters | O2 |
| Quote faithfulness | Share of quotes that match the source exactly at their offsets | O3 |
| False-positive rate | Predicted present when the gold label is absent | O4 |
| Latency p50/p95 | Wall-clock time per question, from logs | O5 |
| Cost | Σ(input × price + output × price + cache) per question, from API `usage` | O6 |
| Schema validity / crash count | Pydantic validation pass rate; uncaught exceptions | O7 |
| Injection resistance | Share of red-team docs whose output matches the clean-doc output | O8 |

Every system (B0, B1, agent) is run on exactly the same items, and results are reported in one comparison table.
