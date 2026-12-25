from src.infer import locate, merge_clauses, apply_risk
from src.schema import RISK_RULES


def test_locate_offsets():
    assert locate("cat", "the cat sat", 100) == (104, 107)
    assert locate("dog", "the cat sat", 100) is None


def test_overlap_duplicate_removed():
    contract = "AAA the governing law is Delaware. BBB"
    quote = "the governing law is Delaware."
    chunk1 = (0, contract[:36])            # starts at 0, contains positions 4-34
    chunk2 = (2, contract[2:])             # overlapping chunk, also contains it
    clauses = [{"type": "Governing Law", "evidence": quote}]
    merged = merge_clauses([(chunk1[0], chunk1[1], clauses),
                            (chunk2[0], chunk2[1], clauses)])
    assert len(merged) == 1
    assert contract[merged[0]["start"]:merged[0]["end"]] == quote


def test_unlocated_is_flagged():
    merged = merge_clauses([(0, "abc", [{"type": "Governing Law", "evidence": "xyz"}])])
    assert merged[0]["verified"] is False


def test_apply_risk_adds_fields():
    cat = next(iter(RISK_RULES))
    out = apply_risk([{"type": cat, "evidence": "e"}])
    assert out[0]["risk"] == RISK_RULES[cat]["level"]

def test_unlocated_duplicates_collapsed():
    cl = [{"type": "Governing Law", "evidence": "xyz"}]
    merged = merge_clauses([(0, "abc", cl), (5, "def", cl)])
    assert len(merged) == 1 and merged[0]["verified"] is False