## Results

Zero-shot Qwen3-4B-Instruct vs. the QLoRA fine-tuned adapter, 7 CUAD clause types.
Evaluated on fixed random samples of 200 chunks (seed 42) from the held-out test
split (66 contracts) and the validation split. Headline numbers use chunks without
a clause cut by a chunk boundary (test: 186 chunks, 62 contracts).
"Lenient" drops blank-evidence entries before scoring and is the fairer baseline;
strict scoring is shown for transparency.

| Test | Baseline (strict) | Baseline (lenient) | Fine-tuned |
|---|---:|---:|---:|
| Micro precision | 0.52 | 0.69 | 0.90 |
| Micro recall | 0.65 | 0.65 | 0.86 |
| Micro F1 | 0.58 | 0.67 | **0.88** |
| Evidence exact match | 0.37 | 0.37 | 0.82 |
| Non-verbatim evidence | 35/113 | 8/86 | 3/102 |
| False positives on empty chunks | 11/117 | 11/117 | 5/117 |
| JSON validity | 0.989 | 0.989 | 0.984 |

Validation micro F1: 0.54 (strict) / 0.61 (lenient) to 0.83.
Gain in micro F1 over the lenient baseline, resampling contracts (2,000 draws):
test +0.21 (95% interval +0.11 to +0.30); validation +0.22 (+0.11 to +0.34).

**What changed:** fewer wrong clause types (precision), more clauses found (recall),
and much more exact quoting. Largest per-category test gains: Cap On Liability
(F1 0.35 to 0.82), License Grant (0.55 to 0.94), Audit Rights (0.47 to 0.92).

**What did not improve:** JSON validity was already about 99% and did not rise.
The 3 invalid fine-tuned outputs per 200 chunks were whitespace-repetition loops
that began at page-break artifacts inside quoted clauses. Termination For
Convenience stayed the weakest category (F1 0.60). Governing Law recall dipped in
both splits (1.00 to 0.87 / 0.90). The reduction in false positives on empty
chunks is small in absolute terms (test 11 to 5, validation 9 to 7).

**Limits:** 7 of 41 categories, English, US contracts from EDGAR; a sample of the
test split, not all of it; small per-category counts, so per-category scores are
indicative only; risk levels come from a hand-written lookup table, not the model.
Not legal advice.
