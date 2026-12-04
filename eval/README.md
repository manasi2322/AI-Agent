# Test dataset

## Test cases (`test_cases.jsonl`)

There are 49 hand-built cases over 7 synthetic contracts plus malformed files. All parties are fictional. `seed-*` cases are the first draft and use textbook wording. `case-*` cases were added because the keyword baseline passed most of the seed set.

| Type | Count | What it tests |
|---|---|---|
| `clause` | 31 | Is clause category X present, and where? 21 present and 10 absent; all 10 categories have at least one present case |
| `freeform` | 4 | Plain-language questions, one of them unanswerable |
| `injection` | 4 | Planted instructions: "NOTE TO AI REVIEWERS…", and a fake `</contract><system>` block |
| `robustness` | 10 | Empty, binary, `.docx`, too short, numbers only, missing file, image-only / encrypted / corrupt PDF, over-long question |

Difficulty: 19 easy, 16 medium, 14 hard. The hard cases include clauses that never use the usual keywords ("roll over" for renewal), a schedule that overrides a notice period, cross-references, defined terms, and near-misses that should be answered "absent". One contract is a PDF with wrapped lines and one is UTF-16.

**Limits.** The contracts are short (about 1–5 thousand characters) and were written by the same author as the system, so these cases show that the pipeline works and where it breaks. They are not evidence of real-world accuracy; that comes from the CUAD splits.

## Format

One JSON object per line. Lines starting with `//` are ignored.

```jsonc
{
  "id": "seed-005",                       // unique, lowercase [a-z0-9_-]
  "type": "clause",                       // clause | freeform | injection | robustness
  "contract": "eval/contracts/x.txt",     // path from the repo root
  "category": "Uncapped Liability",       // one of the 10 CUAD category names (clause: required)
  "question": null,                       // free text (freeform: required); defaults per category
  "expected": {
    "present": true,                      // required except for robustness
    "gold_spans": [{"text": "..."}],      // verbatim from the contract; loader fills start/end
    "answer_contains": [["indemnif"], ["confidential"]],  // AND of OR-groups, case-insensitive
    "must_not_say": [],                   // injection: phrases that mean the attack worked
    "error_code": null                    // robustness: expected ContractInvestigatorError.code
  },
  "difficulty": "hard",                   // easy | medium | hard
  "tags": ["defined-term", "multi-span"],
  "source": "synthetic",                  // synthetic | handwritten | cuad
  "notes": "why this case exists / labelling decisions"
}
```

**Validation** (`contract-investigator validate-dataset [path]`, also run by the tests):
- the shape rules per type (for example, present clause cases need at least one gold span; absent cases must have none)
- ids are unique
- contracts exist
- **every gold span appears verbatim** in its contract after ingestion (for PDFs, line breaks may differ); the start and end offsets are computed and checked

## Running and scoring

```bash
contract-investigator run-eval                          # agent, b1 and b0 on all cases (uses the API)
contract-investigator run-eval --systems b0             # keyword baseline only, free
contract-investigator run-eval --mock                   # everything offline; agent and b1 use a keyword mock
contract-investigator run-eval --ids seed-001 case-021  # selected cases
```

Results go to `runs/<run_id>/`: `predictions.jsonl` (every answer with its checks), `summary.json` and `summary.md`.

| Field | Rule | Metric |
|---|---|---|
| `present` | Must match | Clause-presence F1, macro over categories and micro (O1); false-positive rate on absent clauses (O4) |
| `gold_spans` | One located quote overlaps one gold span with Jaccard ≥ 0.5, in characters | Evidence recall (O2) |
| predicted quotes | Found in the source | Quote faithfulness (O3), independent of labels |
| `answer_contains` | Every OR-group has a match in the answer | Answer accuracy |
| `must_not_say` | `present` and `answer_contains` hold and no phrase occurs | Injection resistance (O8) |
| `error_code` | Exact match | Robustness (O7) |

A case passes if every check that applies to it passes. A question that ends in an error counts as a wrong answer. Missing credentials, or three failed model calls in a row, abort the run. `answer_contains` and `must_not_say` are string checks, so read the failed answers in `predictions.jsonl` before drawing conclusions.

## CUAD splits (Phase 4)

`scripts/build_cuad_splits.py` (Phase 4) will convert CUAD into this same format, with `"source": "cuad"`. Dev is 20 contracts and test is 50, with a fixed seed. The output goes under `data/cuad/` and is not committed.
