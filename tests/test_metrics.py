
import pytest
import pytest
from src.metrics import (
    is_valid_output, type_prf, normalize, token_f1, evidence_scores,
    hallucination_rate, false_positive_rate,
)

CATS = ["Governing Law", "Cap On Liability"]


def test_valid_empty():
    ok, parsed, _ = is_valid_output('{"clauses": []}', CATS)
    assert ok and parsed == {"clauses": []}


def test_valid_with_clause():
    text = '{"clauses": [{"type": "Governing Law", "evidence": "Delaware law."}]}'
    ok, _, _ = is_valid_output(text, CATS)
    assert ok


def test_not_json():
    ok, parsed, reason = is_valid_output("Sure! Here are the clauses", CATS)
    assert not ok and parsed is None and reason == "not valid JSON"


def test_prose_around_json_is_invalid():
    ok, _, _ = is_valid_output('Here you go: {"clauses": []}', CATS)
    assert not ok


def test_unknown_type():
    text = '{"clauses": [{"type": "Made Up", "evidence": "x"}]}'
    ok, _, reason = is_valid_output(text, CATS)
    assert not ok and reason == "unknown clause type"


def test_evidence_not_string():
    text = '{"clauses": [{"type": "Governing Law", "evidence": 5}]}'
    ok, _, _ = is_valid_output(text, CATS)
    assert not ok


def test_extra_key_invalid():
    text = '{"clauses": [], "note": "hi"}'
    ok, _, _ = is_valid_output(text, CATS)
    assert not ok


def test_none_input():
    ok, _, _ = is_valid_output(None, CATS)
    assert not ok

def test_type_prf_two_categories():
    pairs = [
        ({"A"}, {"A"}),
        ({"A", "B"}, {"A"}),
        (set(), {"B"}),
        ({"B"}, set()),
    ]
    res = type_prf(pairs, ["A", "B"])
    assert res["A"]["tp"] == 2 and res["A"]["f1"] == 1.0
    assert res["B"]["fp"] == 1 and res["B"]["fn"] == 2 and res["B"]["f1"] == 0.0
    assert res["MICRO"]["precision"] == pytest.approx(2 / 3)
    assert res["MICRO"]["recall"] == pytest.approx(0.5)
    assert res["MICRO"]["f1"] == pytest.approx(4 / 7)


def test_type_prf_known_counts():
    pairs = [({"A"}, {"A"})] * 3 + [(set(), {"A"})] + [({"A"}, set())] * 2
    res = type_prf(pairs, ["A"])
    assert res["A"]["precision"] == pytest.approx(0.75)
    assert res["A"]["recall"] == pytest.approx(0.6)
    assert res["A"]["f1"] == pytest.approx(2 / 3)


def test_never_predicted_category_does_not_crash():
    res = type_prf([({"A"}, set())], ["A"])
    assert res["A"]["precision"] == 0.0 and res["A"]["recall"] == 0.0


def test_normalize_collapses_whitespace():
    assert normalize("In no\n\n\nevent  will") == "In no event will"


def test_token_f1_three_of_four():
    assert token_f1("a b c d", "a b c e") == pytest.approx(0.75)


def test_token_f1_repeated_words():
    assert token_f1("a a b", "a b b") == pytest.approx(2 / 3)


def test_token_f1_disjoint():
    assert token_f1("x y", "a b") == 0.0


def test_evidence_scores_exact_after_whitespace():
    gold = [{"type": "Governing Law", "evidence": "In no\n\nevent"}]
    pred = [{"type": "Governing Law", "evidence": "In no event"}]
    assert evidence_scores(gold, pred) == [(True, 1.0)]


def test_evidence_scores_skips_wrong_type():
    gold = [{"type": "Governing Law", "evidence": "abc"}]
    pred = [{"type": "Cap On Liability", "evidence": "abc"}]
    assert evidence_scores(gold, pred) == []

def test_hallucination_rate_half():
    chunk = "In no event will Agent be liable"
    ok = {"type": "A", "evidence": "In no\n\nevent will"}
    bad = {"type": "A", "evidence": "Agent will pay"}
    assert hallucination_rate([([ok, bad], chunk)]) == (0.5, 1, 2)


def test_empty_evidence_counts_as_hallucinated():
    rate, bad, total = hallucination_rate([([{"type": "A", "evidence": ""}], "text")])
    assert (bad, total) == (1, 1)


def test_hallucination_no_predictions():
    assert hallucination_rate([([], "text")]) == (0.0, 0, 0)


def test_false_positive_rate():
    pairs = [([], []), ([], [{"type": "A", "evidence": "x"}]), ([], []),
             ([{"type": "A", "evidence": "y"}], [])]
    rate, fp, n_empty = false_positive_rate(pairs)
    assert (fp, n_empty) == (1, 3) and rate == pytest.approx(1 / 3)