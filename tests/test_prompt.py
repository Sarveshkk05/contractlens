"""Tests for prompt.py — build_response output is always valid JSON."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt import build_response


def test_build_response_valid_json():
    clauses = [
        {"type": "Governing Law", "evidence": "This agreement shall be governed by the laws of New York."},
        {"type": "Anti-Assignment", "evidence": "Neither party may assign without consent."},
    ]
    output = build_response(clauses)
    parsed = json.loads(output)
    assert parsed == {"clauses": clauses}


def test_build_response_empty_is_valid_json():
    output = build_response([])
    parsed = json.loads(output)
    assert parsed == {"clauses": []}
