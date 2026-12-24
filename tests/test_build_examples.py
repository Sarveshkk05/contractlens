"""Tests for attach_gold and build_examples on a tiny fake contract."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_examples import attach_gold, build_examples
from gold_spans import get_gold_spans
from schema import CATEGORIES


def _make_fake_contract():
    # Build a synthetic contract where exact indices are easy to read:
    # Chunk 0: [0, 30)   -> contains Governing Law whole [0, 15), cuts Cap On Liability [24, 36)
    # Chunk 1: [20, 50)  -> contains Cap On Liability whole [24, 36)
    # Chunk 2: [50, 80)  -> contains only a non-target category ("Non-Compete") [55, 70)
    text = (
        "NY law governs."          # 0..15  (len 15)
        "AAAAAAAAA"                # 15..24 (len 9)
        "Cap is $100."             # 24..36 (len 12)
        "BBBBBBBBBBBBBB"           # 36..50 (len 14)
        "CCCCC"                    # 50..55 (len 5)
        "No competing!!!"          # 55..70 (len 15)
        "DDDDDDDDDD"               # 70..80 (len 10)
    )
    assert len(text) == 80
    assert text[0:15] == "NY law governs."
    assert text[24:36] == "Cap is $100."
    assert text[55:70] == "No competing!!!"

    chunks = [
        (0, 30, text[0:30]),
        (20, 50, text[20:50]),
        (50, 80, text[50:80]),
    ]
    qa_list = [
        {
            "question": 'Highlight the parts related to "Governing Law" that should be reviewed.',
            "answers": [
                {"text": "NY law governs.", "answer_start": 0},
                {"text": "NY law governs.", "answer_start": 0},  # duplicate
            ],
        },
        {
            "question": 'Highlight the parts related to "Cap On Liability" that should be reviewed.',
            "answers": [{"text": "Cap is $100.", "answer_start": 24}],
        },
        {
            "question": 'Highlight the parts related to "Non-Compete" that should be reviewed.',
            "answers": [{"text": "No competing!!!", "answer_start": 55}],
        },
    ]
    return text, chunks, qa_list


def test_attach_gold_whole_and_partial():
    _, chunks, qa_list = _make_fake_contract()
    spans = get_gold_spans(qa_list, categories=CATEGORIES)
    attached = attach_gold(chunks, spans)

    # Chunk 0: Governing Law whole, Cap On Liability partial
    assert attached[0][0] == [("Governing Law", "NY law governs.", 0, 15)]
    assert attached[0][1] == [("Cap On Liability", "Cap is $100.", 24, 36)]

    # Chunk 1: Cap On Liability whole, no partial
    assert attached[1][0] == [("Cap On Liability", "Cap is $100.", 24, 36)]
    assert attached[1][1] == []

    # Chunk 2: non-target category filtered out -> empty
    assert attached[2] == ([], [])


def test_build_examples_train_skips_cut_chunk_and_dedupes():
    text, chunks, qa_list = _make_fake_contract()
    spans = get_gold_spans(qa_list, categories=CATEGORIES)
    # Also pass an explicit duplicate span to test build_examples deduplication
    spans_with_dup = spans + [spans[0]]

    train_examples = build_examples(chunks, spans_with_dup, "FakeContract", split="train")

    # (b) Chunk 0 has a partial overlap -> excluded for train
    chunk_ranges = [(e["chunk_start"], e["chunk_end"]) for e in train_examples]
    assert chunk_ranges == [(20, 50), (50, 80)]

    # (b) Chunk containing the cut span whole -> positive
    resp_c1 = json.loads(train_examples[0]["response"])
    assert resp_c1 == {"clauses": [{"type": "Cap On Liability", "evidence": "Cap is $100."}]}
    assert train_examples[0]["has_cut_span"] is False

    # (c) Non-target-category chunk -> empty
    resp_c2 = json.loads(train_examples[1]["response"])
    assert resp_c2 == {"clauses": []}
    assert train_examples[1]["has_cut_span"] is False

    # (d) Every evidence string is an exact substring of its chunk text
    for ex in train_examples:
        chunk_text = text[ex["chunk_start"]:ex["chunk_end"]]
        for clause in json.loads(ex["response"])["clauses"]:
            assert clause["evidence"] in chunk_text


def test_build_examples_val_keeps_cut_chunk_and_flags_it():
    text, chunks, qa_list = _make_fake_contract()
    spans = get_gold_spans(qa_list, categories=CATEGORIES)

    for split in ("val", "test"):
        examples = build_examples(chunks, spans, "FakeContract", split=split)
        assert len(examples) == 3

        # (a) Whole span inside chunk 0 -> positive, and flagged because Cap On Liability is cut
        resp_c0 = json.loads(examples[0]["response"])
        assert resp_c0 == {"clauses": [{"type": "Governing Law", "evidence": "NY law governs."}]}
        assert examples[0]["has_cut_span"] is True

        # (b) Whole span inside chunk 1 -> positive, not cut
        resp_c1 = json.loads(examples[1]["response"])
        assert resp_c1 == {"clauses": [{"type": "Cap On Liability", "evidence": "Cap is $100."}]}
        assert examples[1]["has_cut_span"] is False

        # (c) Non-target category only -> empty
        resp_c2 = json.loads(examples[2]["response"])
        assert resp_c2 == {"clauses": []}
        assert examples[2]["has_cut_span"] is False

        # (d) Every evidence string is an exact substring of its chunk text
        for ex in examples:
            chunk_text = text[ex["chunk_start"]:ex["chunk_end"]]
            for clause in json.loads(ex["response"])["clauses"]:
                assert clause["evidence"] in chunk_text


def test_build_examples_dedupes_identical_whole_spans():
    chunks = [(0, 20, "NY law governs here.")]
    dup_spans = [
        ("Governing Law", "NY law governs", 0, 14),
        ("Governing Law", "NY law governs", 0, 14),
    ]
    examples = build_examples(chunks, dup_spans, "DupContract", split="train")
    assert len(examples) == 1
    clauses = json.loads(examples[0]["response"])["clauses"]
    assert clauses == [{"type": "Governing Law", "evidence": "NY law governs"}]
