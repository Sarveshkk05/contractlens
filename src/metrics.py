import json
from collections import Counter


def is_valid_output(text, categories):
    """Return (is_valid, parsed_or_None, reason)."""
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, None, "not valid JSON"

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"clauses"}:
        return False, None, "top level must be an object with only a 'clauses' key"

    clauses = parsed["clauses"]
    if not isinstance(clauses, list):
        return False, None, "'clauses' is not a list"

    for item in clauses:
        if not isinstance(item, dict) or set(item.keys()) != {"type", "evidence"}:
            return False, None, "each clause needs exactly 'type' and 'evidence'"
        if item["type"] not in categories:
            return False, None, "unknown clause type"
        if not isinstance(item["evidence"], str):
            return False, None, "evidence is not a string"

    return True, parsed, "ok"

def safe_div(a, b):
    return a / b if b else 0.0


def type_prf(pairs, categories):
    """pairs: list of (gold_types: set, pred_types: set), one per chunk."""
    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in categories}

    for gold, pred in pairs:
        for c in categories:
            if c in gold and c in pred:
                counts[c]["tp"] += 1
            elif c in pred:
                counts[c]["fp"] += 1
            elif c in gold:
                counts[c]["fn"] += 1

    result = {}
    tp_all = fp_all = fn_all = 0
    for c, d in counts.items():
        p = safe_div(d["tp"], d["tp"] + d["fp"])
        r = safe_div(d["tp"], d["tp"] + d["fn"])
        result[c] = {**d, "precision": p, "recall": r, "f1": safe_div(2 * p * r, p + r)}
        tp_all += d["tp"]
        fp_all += d["fp"]
        fn_all += d["fn"]

    p = safe_div(tp_all, tp_all + fp_all)
    r = safe_div(tp_all, tp_all + fn_all)
    result["MICRO"] = {"tp": tp_all, "fp": fp_all, "fn": fn_all,
                       "precision": p, "recall": r, "f1": safe_div(2 * p * r, p + r)}
    return result


def normalize(s):
    return " ".join(s.split())


def token_f1(pred, gold):
    p = normalize(pred).split()
    g = normalize(gold).split()
    if not p or not g:
        return 1.0 if p == g else 0.0
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def evidence_scores(gold_clauses, pred_clauses):
    """For each predicted clause whose type exists in gold: (exact, best_f1)."""
    results = []
    for pc in pred_clauses:
        golds = [g["evidence"] for g in gold_clauses if g["type"] == pc["type"]]
        if not golds:
            continue
        exact = any(normalize(pc["evidence"]) == normalize(g) for g in golds)
        best = max(token_f1(pc["evidence"], g) for g in golds)
        results.append((exact, best))
    return results

def hallucination_rate(items):
    """items: list of (pred_clauses, chunk_text). Returns (rate, bad, total)."""
    total = bad = 0
    for clauses, chunk in items:
        nchunk = normalize(chunk)
        for c in clauses:
            total += 1
            ne = normalize(c["evidence"])
            if not ne or ne not in nchunk:
                bad += 1
    return safe_div(bad, total), bad, total


def false_positive_rate(pairs):
    """pairs: list of (gold_clauses, pred_clauses). Returns (rate, fp, n_empty)."""
    n_empty = fp = 0
    for gold, pred in pairs:
        if not gold:
            n_empty += 1
            if pred:
                fp += 1
    return safe_div(fp, n_empty), fp, n_empty

def hallucination_rate(items):
    """items: list of (pred_clauses, chunk_text). Returns (rate, bad, total)."""
    total = bad = 0
    for clauses, chunk in items:
        nchunk = normalize(chunk)
        for c in clauses:
            total += 1
            ne = normalize(c["evidence"])
            if not ne or ne not in nchunk:
                bad += 1
    return safe_div(bad, total), bad, total


def false_positive_rate(pairs):
    """pairs: list of (gold_clauses, pred_clauses). Returns (rate, fp, n_empty)."""
    n_empty = fp = 0
    for gold, pred in pairs:
        if not gold:
            n_empty += 1
            if pred:
                fp += 1
    return safe_div(fp, n_empty), fp, n_empty