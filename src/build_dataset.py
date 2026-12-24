"""Build train/val/test JSONL from CUAD contracts (Blocks 5 & 6)."""
from collections import defaultdict
import json
import random
import sys
from pathlib import Path
from statistics import quantiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from transformers import AutoTokenizer

from data_prep import load_cuad, chunk_contract
from gold_spans import get_gold_spans
from split_titles import split_titles
from build_examples import build_examples
from schema import CATEGORIES

OUTPUT_FIELDS = (
    "prompt",
    "response",
    "contract_title",
    "chunk_start",
    "chunk_end",
    "has_cut_span",
)


def is_positive(example: dict) -> bool:
    """Return True if the example's JSON response contains at least one clause."""
    return bool(json.loads(example["response"])["clauses"])


def cap_positive_per_contract(
    positive_examples: list[dict],
    max_per_contract: int,
    rng: random.Random,
) -> list[dict]:
    """Cap positive examples per contract_title at max_per_contract."""
    by_title: dict[str, list[dict]] = defaultdict(list)
    for ex in positive_examples:
        by_title[ex["contract_title"]].append(ex)

    capped: list[dict] = []
    for title in sorted(by_title):
        group = by_title[title]
        if len(group) > max_per_contract:
            capped.extend(rng.sample(group, max_per_contract))
        else:
            capped.extend(group)
    return capped


def downsample_empty_to_ratio(
    positive_examples: list[dict],
    empty_examples: list[dict],
    target_empty_ratio: float,
    rng: random.Random,
) -> list[dict]:
    """Downsample empty_examples so they represent ~target_empty_ratio of positive + empty."""
    if not (0.0 <= target_empty_ratio < 1.0):
        raise ValueError("target_empty_ratio must be in [0, 1)")
    if not empty_examples or target_empty_ratio == 0.0:
        return []
    target_empty = round(len(positive_examples) * target_empty_ratio / (1.0 - target_empty_ratio))
    target_empty = min(target_empty, len(empty_examples))
    if target_empty <= 0:
        return []
    return rng.sample(empty_examples, target_empty)


def _format_length_stats(lengths: list[int], max_seq_len: int) -> str:
    if not lengths:
        return "n=0, p50=0, p95=0, max=0, over_limit=0"
    p50 = quantiles(lengths, n=2)[0] if len(lengths) > 1 else lengths[0]
    p95 = quantiles(lengths, n=20)[18] if len(lengths) > 1 else lengths[0]
    mx = max(lengths)
    over = sum(1 for x in lengths if x > max_seq_len)
    return f"n={len(lengths)}, p50={p50:.0f}, p95={p95:.0f}, max={mx}, >{max_seq_len}={over}"


def build_dataset(
    cuad_path: str | Path,
    test_path: str | Path,
    output_dir: str | Path = "data/processed",
    chunk_size: int = 1000,
    overlap: int = 200,
    max_seq_len: int = 1800,
    target_empty_ratio: float = 0.35,
    max_positive_per_contract: int = 6,
    seed: int = 42,
) -> dict:
    """Build train/val/test JSONL files and return summary stats."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    report_lines: list[str] = []

    def log(msg: str) -> None:
        report_lines.append(msg)

    train_titles, val_titles, test_titles = split_titles(
        cuad_path, test_path, val_size=40, seed=seed
    )
    train_set, val_set, test_set = set(train_titles), set(val_titles), set(test_titles)

    cuad = load_cuad(cuad_path)
    contracts_by_title = {c["title"]: c for c in cuad["data"]}

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    rng = random.Random(seed)

    # --- Block 5: Build raw examples with whole-span + partial-overlap rules ---
    raw_examples: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    raw_stats: dict[str, dict[str, int]] = {
        s: {"chunks": 0, "positives": 0, "empties": 0, "excluded": 0, "has_cut_span": 0}
        for s in ("train", "val", "test")
    }

    for title in sorted(contracts_by_title):
        if title in test_set:
            split = "test"
        elif title in val_set:
            split = "val"
        elif title in train_set:
            split = "train"
        else:
            continue

        contract = contracts_by_title[title]
        text = contract["paragraphs"][0]["context"]
        qa_list = contract["paragraphs"][0]["qas"]
        spans = get_gold_spans(qa_list, categories=CATEGORIES)
        chunks = chunk_contract(text, tok, chunk_size, overlap)
        examples = build_examples(chunks, spans, title, categories=CATEGORIES, split=split)

        # Verify substring invariant on every emitted clause
        for ex in examples:
            chunk_text = text[ex["chunk_start"]:ex["chunk_end"]]
            for clause in json.loads(ex["response"])["clauses"]:
                if clause["evidence"] not in chunk_text:
                    raise AssertionError(
                        f"Evidence not substring of chunk in {title} "
                        f"[{ex['chunk_start']}:{ex['chunk_end']}]"
                    )

        raw_stats[split]["chunks"] += len(chunks)
        raw_stats[split]["excluded"] += len(chunks) - len(examples)
        for ex in examples:
            if is_positive(ex):
                raw_stats[split]["positives"] += 1
            else:
                raw_stats[split]["empties"] += 1
            if ex["has_cut_span"]:
                raw_stats[split]["has_cut_span"] += 1

        raw_examples[split].extend(examples)

    log(f"Block 5 — Raw chunk counts (chunk_size={chunk_size}, overlap={overlap}):")
    for split in ("train", "val", "test"):
        st = raw_stats[split]
        log(
            f"  {split}: chunks={st['chunks']}, positives={st['positives']}, "
            f"empties={st['empties']}, excluded={st['excluded']}, has_cut_span={st['has_cut_span']}"
        )

    # --- Block 6: Token-length report (prompt + response) vs max_seq_len ---
    log("")
    log(f"Block 6 — Token-length report BEFORE filtering (prompt + response, limit={max_seq_len}):")
    all_lengths: list[int] = []
    filtered_examples: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    dropped_stats: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        split_lengths: list[int] = []
        kept: list[dict] = []
        dropped_pos = 0
        dropped_empty = 0

        for ex in raw_examples[split]:
            tok_len = len(tok.encode(ex["prompt"] + ex["response"], add_special_tokens=False))
            split_lengths.append(tok_len)
            all_lengths.append(tok_len)
            if tok_len <= max_seq_len:
                kept.append(ex)
            else:
                if is_positive(ex):
                    dropped_pos += 1
                else:
                    dropped_empty += 1

        filtered_examples[split] = kept
        dropped_stats[split] = {
            "total": dropped_pos + dropped_empty,
            "positives": dropped_pos,
            "empties": dropped_empty,
        }
        log(f"  {split}: {_format_length_stats(split_lengths, max_seq_len)}")

    log(f"  ALL: {_format_length_stats(all_lengths, max_seq_len)}")
    log("")
    log(f"Dropped over max_seq_len ({max_seq_len}):")
    for split in ("train", "val", "test"):
        ds = dropped_stats[split]
        log(f"  {split}: dropped={ds['total']} (positives={ds['positives']}, empties={ds['empties']})")

    # --- Block 6: Cap positives (max 6/contract) and downsample empties in TRAIN only ---
    final_examples: dict[str, list[dict]] = {}

    train_pos_all = [e for e in filtered_examples["train"] if is_positive(e)]
    train_empty_all = [e for e in filtered_examples["train"] if not is_positive(e)]
    train_pos_capped = cap_positive_per_contract(train_pos_all, max_positive_per_contract, rng)
    train_empty_kept = downsample_empty_to_ratio(train_pos_capped, train_empty_all, target_empty_ratio, rng)

    final_examples["train"] = train_pos_capped + train_empty_kept
    final_examples["val"] = list(filtered_examples["val"])
    final_examples["test"] = list(filtered_examples["test"])

    log("")
    log(
        f"TRAIN balancing (cap={max_positive_per_contract} positives/contract, "
        f"target empty={target_empty_ratio:.0%}):"
    )
    log(f"  positives: {len(train_pos_all)} -> {len(train_pos_capped)} (after cap)")
    log(f"  empties:   {len(train_empty_all)} -> {len(train_empty_kept)} (after downsample)")

    # Shuffle each split and write JSONL with exact required fields
    log("")
    log("Final written JSONL counts:")
    final_stats: dict[str, dict[str, int | float]] = {}
    for split in ("train", "val", "test"):
        rows = final_examples[split]
        rng.shuffle(rows)

        out_path = output / f"{split}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for ex in rows:
                record = {k: ex[k] for k in OUTPUT_FIELDS}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        n_pos = sum(1 for e in rows if is_positive(e))
        n_empty = len(rows) - n_pos
        n_cut = sum(1 for e in rows if e["has_cut_span"])
        empty_pct = (100.0 * n_empty / len(rows)) if rows else 0.0
        final_stats[split] = {
            "total": len(rows),
            "positives": n_pos,
            "empties": n_empty,
            "empty_pct": empty_pct,
            "has_cut_span": n_cut,
        }
        log(
            f"  {split}.jsonl: total={len(rows)}, positives={n_pos}, "
            f"empties={n_empty} ({empty_pct:.1f}%), has_cut_span={n_cut}"
        )

    report = "\n".join(report_lines)
    (output / "build_log.txt").write_text(report, encoding="utf-8")
    print(report)
    return {
        "raw_stats": raw_stats,
        "dropped_stats": dropped_stats,
        "final_stats": final_stats,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_dataset(
        root / "data" / "raw" / "cuad_data" / "CUADv1.json",
        root / "data" / "raw" / "cuad_data" / "test.json",
        output_dir=root / "data" / "processed",
        chunk_size=1000,
        overlap=200,
        max_seq_len=1800,
        target_empty_ratio=0.35,
        max_positive_per_contract=6,
        seed=42,
    )
