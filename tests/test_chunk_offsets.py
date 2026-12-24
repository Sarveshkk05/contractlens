"""TDD test for chunk_offsets — written before the function body."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from data_prep import chunk_offsets


def test_chunk_offsets_basic():
    token_offsets = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]
    result = chunk_offsets(token_offsets, chunk_size=4, overlap=2)
    assert result == [(0, 7), (4, 11), (8, 13)]


def test_chunk_offsets_empty():
    assert chunk_offsets([], chunk_size=4, overlap=2) == []


def test_chunk_offsets_single_token():
    assert chunk_offsets([(0, 5)], chunk_size=4, overlap=2) == [(0, 5)]


def test_chunk_offsets_chunk_size_larger_than_n():
    token_offsets = [(0, 1), (2, 3)]
    assert chunk_offsets(token_offsets, chunk_size=10, overlap=2) == [(0, 3)]


def test_chunk_offsets_zero_overlap():
    token_offsets = [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert chunk_offsets(token_offsets, chunk_size=2, overlap=0) == [(0, 3), (4, 7)]


def test_chunk_offsets_overlap_gte_chunk_size_raises():
    token_offsets = [(0, 1), (2, 3), (4, 5)]
    with pytest.raises(ValueError):
        chunk_offsets(token_offsets, chunk_size=2, overlap=2)
    with pytest.raises(ValueError):
        chunk_offsets(token_offsets, chunk_size=2, overlap=3)


def test_chunk_offsets_invalid_args_raise():
    token_offsets = [(0, 1), (2, 3)]
    with pytest.raises(ValueError):
        chunk_offsets(token_offsets, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_offsets(token_offsets, chunk_size=2, overlap=-1)
