import json
import re
from src.schema import RISK_RULES, CATEGORIES
from src.prompt import build_prompt
from src.data_prep import chunk_contract
from src.metrics import is_valid_output


def repair_loop(text):
    """Cut a whitespace loop and keep complete clauses. Returns text or None."""
    m = re.search(r"(?:\\n){10,}", text)
    if not m:
        return None
    head = text[:m.start()]
    k = head.rfind("}")
    if k == -1:
        return '{"clauses": []}'
    fixed = head[:k + 1] + "]}"
    try:
        json.loads(fixed)
    except json.JSONDecodeError:
        return None
    return fixed


def parse_generation(text):
    """Return (clauses, status) with status in {'ok', 'repaired', 'invalid'}."""
    ok, parsed, _ = is_valid_output(text, CATEGORIES)
    if ok:
        return parsed["clauses"], "ok"
    fixed = repair_loop(text)
    if fixed is not None:
        ok, parsed, _ = is_valid_output(fixed, CATEGORIES)
        if ok:
            return parsed["clauses"], "repaired"
    return None, "invalid"


def locate(evidence, chunk_text, chunk_start):
    """Return (start, end) in contract coordinates, or None if not found."""
    i = chunk_text.find(evidence)
    if i == -1:
        return None
    return chunk_start + i, chunk_start + i + len(evidence)


def merge_clauses(per_chunk):
    """per_chunk: list of (chunk_start, chunk_text, clauses)."""
    located, unlocated = [], []
    for chunk_start, chunk_text, clauses in per_chunk:
        for c in clauses:
            pos = locate(c["evidence"], chunk_text, chunk_start)
            if pos is None:
                unlocated.append({"type": c["type"], "evidence": c["evidence"],
                                  "start": None, "end": None, "verified": False})
            else:
                located.append({"type": c["type"], "evidence": c["evidence"],
                                "start": pos[0], "end": pos[1], "verified": True})

    located.sort(key=lambda f: (f["type"], f["start"]))
    merged = []
    for f in located:
        last = merged[-1] if merged else None
        if last and last["type"] == f["type"] and f["start"] < last["end"]:
            if (f["end"] - f["start"]) > (last["end"] - last["start"]):
                merged[-1] = f          # overlap: keep the longer span
        else:
            merged.append(f)
    merged.sort(key=lambda f: f["start"])

    seen, unique_unlocated = set(), []
    for u in unlocated:
        key = (u["type"], u["evidence"])
        if key not in seen:
            seen.add(key)
            unique_unlocated.append(u)

    return merged + unique_unlocated


def apply_risk(clauses):
    out = []
    for c in clauses:
        rule = RISK_RULES[c["type"]]
        out.append({**c, "risk": rule["level"], "risk_reason": rule["reason"]})
    return out


def analyze_contract(text, tokenizer, generate_fn, chunk_size=1000, overlap=200):
    chunks = chunk_contract(text, tokenizer, chunk_size, overlap)  # (start, end, text)
    rows = [{"prompt": build_prompt(t, CATEGORIES)} for _, _, t in chunks]
    outs = []
    for i in range(0, len(rows), 8):
        outs.extend(generate_fn(rows[i:i + 8]))
    per_chunk, repaired, invalid = [], 0, 0
    for (start, end, chunk_text), g in zip(chunks, outs):
        clauses, status = parse_generation(g)
        if status == "invalid":
            invalid += 1
            continue
        repaired += status == "repaired"
        kept = [c for c in clauses if c["evidence"].strip()]
        per_chunk.append((start, chunk_text, kept))
    return {"clauses": apply_risk(merge_clauses(per_chunk)), "n_chunks": len(chunks),
            "repaired_chunks": repaired, "invalid_chunks": invalid}