# ContractLens: Design

## 1. Problem
Given a chunk of a commercial contract, return which target clause types
are present, each with verbatim evidence, as JSON. Risk levels are added
afterward by a hand-written lookup table, not by the model.

## 2. Data (measured)
- CUAD v1: 510 contracts, 1 paragraph each, 41 questions each.
- Span check: 13,823 answers, 0 mismatches (context[start:start+len] == text).
- Empty question slots: 14,208 / 20,910 = 67.95%.
- Contract length: median 33,143 chars (~5,300 tokens), max 338,211 chars
  (~50,000 tokens, 30-contract sample).
- Consequence: contracts are far too long for one training example, and
  absence is the common case.

## 3. Categories (7)
Names must match the parsed CUAD names exactly.

| Category | Contracts present | Why chosen |
|---|---:|---|
| Governing Law | 437 | Very common, short span, easy anchor |
| Anti-Assignment | 374 | Common, medium span, affects sale or merger |
| Cap On Liability | 275 | Longer span, key financial-exposure clause |
| License Grant | 255 | Long and varied wording, a harder test |
| Audit Rights | 214 | Medium frequency, distinct wording |
| Termination For Convenience | 183 | Medium span, affects planning and revenue |
| Renewal Term | 176 | Short span, easily confused with termination clauses |

Rule: if any category appears in fewer than ~100 contracts, swap it for a
more common one.

## 4. Output schema
{"clauses": [{"type": "<category>", "evidence": "<verbatim text>"}]}

- `type` is one of the 7 categories.
- `evidence` is an exact substring of the input chunk (no paraphrase).
- Several spans of one category in a chunk become separate entries.
- No target clause present: {"clauses": []}.
- Output is JSON only, no extra text.

## 5. Chunking
- Unit: Qwen3 tokenizer tokens. Chunk size 1,000, overlap 200.
- Why 1,000: fits a free 16 GB GPU with room for prompt and response, and
  gives ~5 chunks for a median contract.
- Why 200: larger than most target spans, so a clause cut by one chunk
  boundary usually sits whole in the next chunk.
- Chunks carry character offsets (start, end) into the contract.
- Whole-span rule: a clause is attached to a chunk only if its entire span
  lies inside the chunk. A span cut by a boundary is not attached to
  either chunk (no chunk expansion).
- Check before building: for the 7 categories, compute the 95th percentile
  and max span length in tokens: p95 = <COMPUTE>, max = <COMPUTE>. If a few spans
  exceed ~200 tokens, drop those training examples and note how many.
- Merging overlapping outputs happens at inference time (section 11),
  not in training data.

## 6. Splits
- Test: test.json (102 contracts). Not touched until final evaluation.
- Validation: 40 contracts sampled from the 408 training contracts, with a
  fixed random seed (42).
- Train: the remaining 368.
- Always split by contract, never by chunk.
- Checks, run as tests: no title appears in two splits; train + val + test
  = 510 unique titles; each of the 7 categories has at least 5
  positive chunks in train and val.

## 7. Training data mix
- Target: ~1,000 training examples, 1 epoch.
- Keep ~35% empty chunks and ~65% chunks with at least one target clause.
  Reason: with all chunks the model learns to always answer empty, but with
  no empties it never learns absence.
- Cap chunks per contract (at most ~6 positive chunks) so very long
  contracts do not dominate.
- Validation and test keep the natural chunk distribution, so false-positive
  rates are honest.
- Drop any example longer than the max sequence length (see section 8).

## 8. Model and training
- Base: Qwen3-4B-Instruct-2507. Fallback if memory or time fails: a smaller
  Qwen3 instruct model (verify the exact name on the Hub).
- QLoRA: 4-bit NF4, LoRA r=16, alpha=32, target all linear layers.
- LoRA dropout 0 (Unsloth's fast path; revisit only if overfitting).
- Max sequence length 1,800 (1,000 chunk + ~150 prompt + response budget).
- Starting values: learning rate 2e-4, effective batch size 16, loss on
  the response tokens only. Tune only if the sanity run fails.
- Sanity run first: 20 examples must drive the loss near zero.
- Prompt and response formatting live in one shared file, src/prompt.py,
  used by both dataset building and generation.

## 9. Risk rules (looked up after extraction)
Rough triage heuristics, not legal advice. Edit the reasons in your own words.

| Category | Level | Reason |
|---|---|---|
| Governing Law | low | Informational, but sets which law and courts apply |
| Anti-Assignment | medium | Can block transferring the contract in a sale or merger |
| Cap On Liability | medium | Limits recovery if the other side fails |
| License Grant | high | Defines scope of rights and restrictions on use |
| Audit Rights | medium | Lets the other side inspect records, costing time and data exposure |
| Termination For Convenience | medium | Allows exit without cause, which affects planning and revenue |
| Renewal Term | low | Controls auto-renewal and notice timing |

## 10. Metrics (computed on the laptop from a predictions file)
1. JSON validity rate.
2. Per-category precision, recall and F1 at the chunk level (type present
   or absent).
3. Evidence match: exact match and token-level F1 against gold spans.
4. Hallucinated-evidence rate: share of evidence strings that are not
   substrings of the chunk.
5. False-positive rate on chunks with no gold clause.
- Baseline: the same base model, zero-shot, on the same chunks.
- Every metric gets a unit test on hand-built examples with known answers.

## 11. Inference pipeline (infer.py)
Chunk the contract, run the model on each chunk, parse and validate the
JSON (retry or fall back on invalid output), merge across chunks,
deduplicate overlapping evidence by character offset, then apply the risk
table.

## 12. Where things run
- Laptop: data prep, chunking, metrics, tests, merge logic, risk lookup,
  demo.
- Colab/Kaggle: training and generation only. Handoff through GitHub (code),
  Hugging Face Hub (data, adapter) and JSONL prediction files.

## 13. Known limitations
- CUAD is English-only, US-centric, built from EDGAR contracts.
- Risk levels are rough heuristics, not legal advice.
- A clause cut by a chunk boundary can be missed.
- Rare categories give noisy per-category scores.
- A 7-category subset is not the full 41-category task.

## 14. Schedule (base version by Dec 25)
- Wed: schema, prompt, chunker with tests, Colab round trip.
- Thu: dataset builder, metrics, zero-shot baseline, start training.
- Fri: fine-tuned generation, scoring, failure analysis, infer.py, README.