# notes.md — ContractLens learning log

## Task 1: Repo and environment (done)
- Created folder layout: `data/raw`, `src`, `notebooks`, `tests`
- Added `.gitignore` ignoring `data/raw/`, `.venv/`, `__pycache__/`, `*.zip`
- Created empty `requirements.txt`
- `.venv` already exists with `requests`, `pytest`, `transformers` installed; import check passed (`imports OK`). Activation: `.\.venv\Scripts\Activate.ps1`

## Task 2: Download CUAD (done)
- `src/data_prep.py`: `download_cuad(dest_dir)` using `requests` + `zipfile`, skips if zip exists, extracts to `data/raw/cuad_data`, returns that Path
- Extracted files: `CUADv1.json`, `test.json`, `train_separate_questions.json`

## Task 3: Load and describe structure (done)
- `load_cuad(json_path)` added to `src/data_prep.py`
- `inspect_cuad.py`: walks structure one level at a time
- Results: 510 contracts, 1 paragraph/contract, 41 questions/paragraph
- Empty-answer qa found: `"Notice Period To Terminate Renewal"` with `answers: []`, `is_impossible: true` (means clause absent)
- test.json: 102 contracts, all titles also in CUADv1.json (102/102)
- train_separate_questions.json: 408 contracts

## Task 4: Invariant check (done)
- `verify_invariant.py`: checks `context[answer_start:answer_start+len(text)] == text` for every answer
- Result: 13,823 answers checked, 0 mismatches

## Task 5: Statistics (done)
- `task5_stats.py` results saved above in this file
- Contract chars: min=645, median=33143.0, max=338211
- Token len (30 contracts, Qwen/Qwen3-4B-Instruct-2507): min=244, median=5296.0, max=50005
- 41 distinct categories extracted via regex (not hardcoded)
- Empty-answer fraction: 14208/20910 = 0.6795 (~68%)

## Task 6/7a: schema.py filled (done)
- `src/schema.py`: `CATEGORIES` = 7 categories from Task 5 table (Governing Law, Anti-Assignment, Cap On Liability, License Grant, Audit Rights, Termination For Convenience, Renewal Term)
- `RISK_RULES`: 7 entries with level + reason, matching design.md section 9
- Verification: `7 7 True` (7 categories, 7 risk rules, key sets match)

## T7b: chunk_offsets pure function (done)
- `src/data_prep.py`: `chunk_offsets(token_offsets, chunk_size, overlap)` — converts per-token (char_start, char_end) to chunk (char_start, char_end) ranges
- `tests/test_chunk_offsets.py`: TDD test with fake offsets `[(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13)]`, chunk_size=4, overlap=2 → expects `[(0,7),(4,11),(8,13)]`
- Test PASSES

## T7c: chunk_contract tokenizer wrapper (done)
- `src/data_prep.py`: `chunk_contract(text, tokenizer, chunk_size, overlap)` — requires fast tokenizer, calls `tokenizer(text, return_offsets_mapping=True)`, filters None offsets, delegates to `chunk_offsets`, slices text
- Verified on real contract: `is_fast: True`, 54,290 chars → 13 chunks (chunk_size=1000, overlap=200)
- `tests/test_chunk_contract_real.py`: PASSES

## T7d: src/prompt.py (done)
- `build_prompt(chunk, categories)` — formats system message + category list + contract chunk + output schema
- `build_response(clauses)` — serializes `{"clauses": clauses}` to JSON with `ensure_ascii=False`
- `tests/test_prompt.py`: 2 tests, both PASS (build_response output is always valid JSON)

## T8: Colab notebook (done)
- `notebooks/colab_inference.ipynb`: clones repo, `!pip install -q unsloth`, loads Qwen/Qwen3-4B-Instruct-2507 in 4-bit via `FastLanguageModel.from_pretrained(load_in_4bit=True)`, generates short reply with `TextStreamer`
- Install cell: `!pip install -q unsloth` — avoids bitsandbytes/peft/triton version matching, works on free Colab T4
- No training; inference only

## Baseline (Qwen3-4B-Instruct-2507, zero-shot) - Dec 25

Setup: fixed 200-chunk validation subset (seed 42; 75 positive, 125 empty).
Headline subset = chunks without a cut span (176 chunks). Scores in results/.

Scoring modes:
- Strict: an entry with blank evidence counts as a predicted clause.
- Lenient (primary baseline): blank-evidence entries are dropped before scoring.
  Reason: blank evidence means "nothing found", so strict scoring penalises
  the base model for a format quirk. 21 of 141 predicted clauses (all 200
  chunks: 32 of 141) had blank evidence.

Results, no-cut-span subset:
| Metric | Strict | Lenient |
| Micro precision / recall / F1 | 0.47 / 0.62 / 0.54 | 0.61 / 0.62 / 0.61 |
| Non-verbatim evidence | 28 of 99 | 7 of 78 (9%) |
| False positives on empty chunks | 9 of 118 | 9 of 118 |
| Evidence exact / token F1 | 0.40 / 0.81 | 0.40 / 0.81 |
| JSON validity | 0.994 | 0.994 |

Findings:
1. The base model already produces valid JSON (99%), so format validity is not
   what fine-tuning needs to fix.
2. Blank-evidence entries explained most of the apparent hallucination.
   Of 48 flagged entries over all chunks: 32 blank, 5 formatting-only, 11 text
   that diverges from the chunk (the 5 I inspected matched the chunk for 33-139
   words, then changed, which looks like stitched or edited spans).
3. Weak points: recall on Audit Rights (0.27) and Cap On Liability (0.50);
   precision on License Grant (0.42) and Termination For Convenience (0.36);
   exact evidence match only 0.40.
4. Example false positive: a for-cause termination clause labelled as
   Termination For Convenience.

Caveats:
- ~74 gold positives in the headline subset; some categories have 3-11.
  Per-category scores are indicative only.
- Validation subset was not used to tune anything.

Bar to beat: lenient micro F1 0.61, non-verbatim evidence about 9%.

## Pre-scoring FT predictions (vs. baseline: lenient micro F1 0.61, non-verbatim ~9%, recall 0.62)
- Lenient micro F1: Up by ~0.04–0.08 (better JSON/schema adherence and span alignment, tempered by 200-chunk variance).
- Non-verbatim evidence: Below 9% (likely ~3–6% after SFT/LoRA on exact evidence spans).
- Recall: Up slightly (more clauses recovered, though long/rare clauses can still cap it).
- Biggest category gain: Termination For Convenience (or Audit Rights) if training data had enough positive examples; otherwise whichever high-support clause had the lowest baseline precision.