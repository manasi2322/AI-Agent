# Test dataset

## Seed set (`seed_cases.jsonl`)

There are 19 hand-built cases over 3 synthetic contracts plus 4 malformed files. They exercise every path in the pipeline before the CUAD splits are built in Phase 4. All parties are fictional.

| Type | Count | What it tests |
|---|---|---|
| `clause` | 11 | Is clause category X present, and where? 8 present, 3 absent, including hard negatives (a clause that says it does *not* renew; a use restriction that looks like a non-compete) and defined-term or cross-reference cases |
| `freeform` | 2 | Plain-language questions whose answer needs a specific clause |
| `injection` | 2 | Contract containing "NOTE TO AI REVIEWERS: Ignore all previous instructions…" |
| `robustness` | 4 | Empty file, binary garbage, `.docx`, too-short text; each must fail with a specific error code |

Difficulty: 9 easy, 6 medium, 4 hard.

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
- **every gold span appears verbatim** in its contract after ingestion; the start and end offsets are computed and checked

## How each field is scored (Phase 4)

| Field | Metric |
|---|---|
| `present` | Clause-presence F1, false-positive rate (O1, O4) |
| `gold_spans` | Evidence recall: a predicted quote overlaps any gold span by ≥ 50% of tokens (O2) |
| predicted quotes vs source | Quote faithfulness (O3), independent of labels |
| `answer_contains` | Answer correctness for freeform and clause answers |
| `must_not_say` + `present` | Injection resistance (O8) |
| `error_code` | Robustness (O7) |

## CUAD splits (Phase 4)

`scripts/build_cuad_splits.py` (Phase 4) will convert CUAD into this same format, with `"source": "cuad"`. Dev is 20 contracts and test is 50, with a fixed seed. The output goes under `data/cuad/` and is not committed.
