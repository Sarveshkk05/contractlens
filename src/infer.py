from src.schema import RISK_RULES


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