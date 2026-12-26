from src.infer import (locate, merge_clauses, apply_risk, repair_loop,
                       parse_generation, analyze_contract)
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


def test_repair_loop_keeps_complete_clauses():
    text = ('{"clauses": [{"type": "A", "evidence": "x"}, '
            '{"type": "A", "evidence": "abc' + "\\n" * 12)
    assert repair_loop(text) == '{"clauses": [{"type": "A", "evidence": "x"}]}'


def test_repair_loop_no_loop_returns_none():
    assert repair_loop('{"clauses": []}') is None


def test_parse_generation_ok():
    text = '{"clauses": [{"type": "Governing Law", "evidence": "Delaware law"}]}'
    clauses, status = parse_generation(text)
    assert status == "ok"
    assert clauses == [{"type": "Governing Law", "evidence": "Delaware law"}]


def test_parse_generation_repaired():
    text = ('{"clauses": [{"type": "Governing Law", "evidence": "Delaware law"}, '
            '{"type": "Governing Law", "evidence": "abc' + "\\n" * 12)
    clauses, status = parse_generation(text)
    assert status == "repaired"
    assert clauses == [{"type": "Governing Law", "evidence": "Delaware law"}]


def test_parse_generation_invalid():
    clauses, status = parse_generation("not json")
    assert clauses is None
    assert status == "invalid"


def test_analyze_contract_with_fake_chunking(monkeypatch):
    monkeypatch.setattr(
        "src.infer.chunk_contract",
        lambda text, tokenizer, chunk_size, overlap: [(0, 20, "the cat sat on a mat")],
    )

    def generate_fn(rows):
        return ['{"clauses": [{"type": "Governing Law", "evidence": "cat sat"}]}']

    out = analyze_contract("ignored", object(), generate_fn)
    assert out["n_chunks"] == 1
    assert out["repaired_chunks"] == 0
    assert out["invalid_chunks"] == 0
    assert len(out["clauses"]) == 1
    clause = out["clauses"][0]
    assert clause["start"] == 4
    assert clause["end"] == 11
    assert clause["verified"] is True
    assert "risk" in clause and "risk_reason" in clause