"""Tests for build_dataset helpers and JSONL output schema."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_dataset import (
    OUTPUT_FIELDS,
    cap_positive_per_contract,
    downsample_empty_to_ratio,
)


def _pos(title: str, idx: int) -> dict:
    return {
        "prompt": f"P-{title}-{idx}",
        "response": '{"clauses": [{"type": "Governing Law", "evidence": "NY law."}]}',
        "contract_title": title,
        "chunk_start": idx,
        "chunk_end": idx + 10,
        "has_cut_span": False,
    }


def _empty(title: str, idx: int) -> dict:
    return {
        "prompt": f"E-{title}-{idx}",
        "response": '{"clauses": []}',
        "contract_title": title,
        "chunk_start": idx,
        "chunk_end": idx + 10,
        "has_cut_span": False,
    }


def test_cap_positive_per_contract():
    examples = [_pos("A", i) for i in range(10)] + [_pos("B", i) for i in range(3)]
    rng = random.Random(42)
    capped = cap_positive_per_contract(examples, max_per_contract=6, rng=rng)
    assert len(capped) == 9
    assert sum(1 for e in capped if e["contract_title"] == "A") == 6
    assert sum(1 for e in capped if e["contract_title"] == "B") == 3


def test_downsample_empty_to_ratio():
    positives = [_pos("A", i) for i in range(65)]
    empties = [_empty("A", i) for i in range(200)]
    rng = random.Random(42)
    kept_empty = downsample_empty_to_ratio(positives, empties, target_empty_ratio=0.35, rng=rng)
    assert len(kept_empty) == 35
    ratio = len(kept_empty) / (len(positives) + len(kept_empty))
    assert abs(ratio - 0.35) < 0.01


def test_downsample_empty_clamps_when_fewer_available():
    positives = [_pos("A", i) for i in range(100)]
    empties = [_empty("A", i) for i in range(10)]
    rng = random.Random(42)
    kept_empty = downsample_empty_to_ratio(positives, empties, target_empty_ratio=0.35, rng=rng)
    assert len(kept_empty) == 10


def test_output_fields_contract():
    assert set(OUTPUT_FIELDS) == {
        "prompt",
        "response",
        "contract_title",
        "chunk_start",
        "chunk_end",
        "has_cut_span",
    }
    rec = {k: _pos("T1", 0)[k] for k in OUTPUT_FIELDS}
    parsed = json.loads(json.dumps(rec))
    assert set(parsed.keys()) == set(OUTPUT_FIELDS)
    json.loads(parsed["response"])
