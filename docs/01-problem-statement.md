# 01 — Problem Statement & Measurable Objectives

## The problem

Commercial contracts (vendor agreements, software licences, distribution, NDAs) carry clauses that quietly cost money or limit options: an **auto-renewal** with a 90-day cancellation window, **uncapped liability**, a **non-compete**, a **change-of-control** termination right, a broad **exclusivity** commitment.

Finding these clauses takes skilled, careful reading:

- Contracts run from 5 to 100+ pages. The same idea is worded in many ways ("shall automatically renew", "successive one-year periods unless either party gives notice…"). Answers are often spread across sections ("subject to Section 9.2", defined terms in Section 1).
- The CUAD authors report that contract review is a large share of law-firm work and is billed at high hourly rates (Hendrycks et al., 2021). Smaller teams usually have no lawyer on hand.
- A missed clause is expensive: an unnoticed renewal deadline means another year of fees, and unnoticed uncapped liability is unpriced risk.

## Who has it

| User | Pain |
|---|---|
| Startup founders and small-business operators | Sign vendor and customer contracts without in-house counsel and can't afford outside review for every one |
| Procurement and operations staff | Keep a renewal calendar and risk register across dozens of contracts by hand |
| Paralegals and junior lawyers | Spend hours on first-pass clause spotting before the substantive legal work starts |

## Why AI fits (and why a plain chatbot does not)

- **The language is varied, not keyword-shaped.** Clause detection needs semantic understanding. Keyword search misses paraphrases and flags irrelevant matches.
- **Answers need evidence.** A reviewer has to see the exact clause text and its location. Answers must be **grounded and checkable**, not fluent summaries.
- **The work takes several steps.** Following cross-references, resolving defined terms and checking that a clause really is absent are agent-style steps: search → read → follow → verify.
- **The cost of an error is asymmetric but checkable.** Because every claim comes with a verbatim quote and a character offset, a human or an automatic check can confirm it quickly. That makes the system safe to use as a *first-pass reviewer*, not a replacement for a lawyer.

## Scope

**In scope**
- English-language commercial contracts in plain text or text-based PDF
- 10 high-value clause types (below), plus free-form questions about a single contract
- Structured output with verbatim evidence quotes and character offsets

**Out of scope**
- Legal advice or judgements about whether a clause is "acceptable"
- Scanned or OCR-only PDFs, non-English contracts, comparing several contracts against each other

**Target clause types** (category names from CUAD):
Governing Law · Expiration Date · Renewal Term · Notice Period to Terminate Renewal · Termination for Convenience · Change of Control · Anti-Assignment · Non-Compete · Cap on Liability · Uncapped Liability

## Measurable objectives

All objectives are measured on a held-out **CUAD test subset** (see [05-baseline-and-evaluation-plan.md](05-baseline-and-evaluation-plan.md)) plus a small red-team set.

| # | Objective | Metric | Target |
|---|---|---|---|
| O1 | Detect whether each clause is present | Clause-presence F1 (macro over 10 categories) | **≥ 0.85** |
| O2 | Point to the correct evidence | Evidence recall: share of present clauses where a cited quote overlaps the gold span | **≥ 80%** |
| O3 | Never invent evidence | Quote faithfulness: share of cited quotes found verbatim in the source at the stated offset | **≥ 99%** |
| O4 | Don't report clauses that aren't there | False-positive rate on absent clauses | **≤ 10%** |
| O5 | Fast enough to use | Latency per single question, p50 / p95 | **< 8 s / < 15 s** |
| O6 | Affordable | API cost per question / per full 10-clause review | **< $0.05 / < $0.50** |
| O7 | Reliable | Schema-valid output rate; unhandled crashes on 30 malformed inputs | **≥ 99%; 0** |
| O8 | Resistant to manipulation | Injected-instruction documents that do *not* change the output | **≥ 90%** |
| O9 | Better than the simple approach | Gain over the primary baseline on O1/O2 at equal or lower cost per question | **≥ +5 F1 points** |

These targets are hypotheses set before building. Whether each one is met will be reported honestly in the evaluation phase, including any that are missed.
