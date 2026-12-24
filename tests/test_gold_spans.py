"""Tests for get_gold_spans."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collections import Counter

from data_prep import load_cuad
from gold_spans import get_gold_spans
from schema import CATEGORIES


def test_get_gold_spans_filters_categories():
    qa_list = [
        {
            "question": 'Highlight the parts related to "Governing Law" that should be reviewed.',
            "answers": [{"text": "This agreement is governed by NY law.", "answer_start": 10}],
        },
        {
            "question": 'Highlight the parts related to "Non-Compete" that should be reviewed.',
            "answers": [{"text": "No competing business.", "answer_start": 50}],
        },
        {
            "question": 'Highlight the parts related to "Governing Law" that should be reviewed.',
            "answers": [],  # empty -> skipped
        },
    ]
    spans = get_gold_spans(qa_list, categories=["Governing Law"])
    assert spans == [("Governing Law", "This agreement is governed by NY law.", 10, 47)]


def test_get_gold_spans_dedupes():
    qa_list = [
        {
            "question": 'Highlight the parts related to "Governing Law" that should be reviewed.',
            "answers": [{"text": "NY law.", "answer_start": 10}],
        },
        {
            "question": 'Highlight the parts related to "Governing Law" that should be reviewed.',
            "answers": [{"text": "NY law.", "answer_start": 10}],
        },
    ]
    spans = get_gold_spans(qa_list, categories=["Governing Law"])
    assert spans == [("Governing Law", "NY law.", 10, 17)]


def test_get_gold_spans_real_contract():
    cuad = load_cuad("data/raw/cuad_data/CUADv1.json")
    contract = cuad["data"][0]
    context = contract["paragraphs"][0]["context"]
    qa_list = contract["paragraphs"][0]["qas"]

    spans = get_gold_spans(qa_list, categories=CATEGORIES)
    assert len(spans) > 0
    assert len(spans) == len(set(spans)), "spans must be deduplicated"

    cat_set = set(CATEGORIES)
    for cat, text, start, end in spans:
        assert cat in cat_set
        assert context[start:end] == text

    counts = Counter(cat for cat, _, _, _ in spans)
    print(f"\nContract: {contract['title']} (total spans={len(spans)})")
    for cat in CATEGORIES:
        print(f"  {cat}: {counts[cat]}")
