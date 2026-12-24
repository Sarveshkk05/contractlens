"""Tests for split_titles."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from split_titles import split_titles


def test_split_titles_counts_and_no_overlap():
    train, val, test = split_titles(
        "data/raw/cuad_data/CUADv1.json",
        "data/raw/cuad_data/test.json",
        val_size=40,
        seed=42,
    )
    assert len(test) == 102
    assert len(val) == 40
    assert len(train) == 368
    assert len(train) + len(val) + len(test) == 510

    train_set, val_set, test_set = set(train), set(val), set(test)
    assert train_set & val_set == set()
    assert train_set & test_set == set()
    assert val_set & test_set == set()
    assert len(train_set | val_set | test_set) == 510
