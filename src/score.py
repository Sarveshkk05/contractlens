import json
import sys
from collections import Counter
from pathlib import Path
DROP_EMPTY = "--drop-empty" in sys.argv

from src.schema import CATEGORIES
from src.data_prep import load_cuad
from src.metrics import (is_valid_output, type_prf, evidence_scores,
                         hallucination_rate, false_positive_rate, safe_div)


def load_contexts(path="data/raw/cuad_data/CUADv1.json"):
    raw = load_cuad(path)
    return {c["title"]: c["paragraphs"][0]["context"] for c in raw["data"]}


def score(rows, contexts):
    reasons = Counter()
    type_pairs, ev, hall_items, fp_pairs = [], [], [], []
    n_valid = 0
    n_empty_ev = 0
    for r in rows:
        gold = json.loads(r["response"])["clauses"]
        ok, parsed, reason = is_valid_output(r["generation"], CATEGORIES)
        reasons[reason] += 1
        n_valid += ok
        pred = parsed["clauses"] if ok else []
        n_empty_ev += sum(1 for p in pred if not p["evidence"].strip())
        if DROP_EMPTY:
            pred = [p for p in pred if p["evidence"].strip()]
        chunk = contexts[r["contract_title"]][r["chunk_start"]:r["chunk_end"]]
        assert chunk in r["prompt"], "chunk offsets do not match the prompt"
        type_pairs.append(({g["type"] for g in gold}, {p["type"] for p in pred}))
        ev.extend(evidence_scores(gold, pred))
        hall_items.append((pred, chunk))
        fp_pairs.append((gold, pred))
    h_rate, h_bad, h_total = hallucination_rate(hall_items)
    fp_rate, fp, n_empty = false_positive_rate(fp_pairs)
    return {
        "empty_evidence_entries": n_empty_ev,
        "n_chunks": len(rows),
        "json_validity": safe_div(n_valid, len(rows)),
        "invalid_reasons": dict(reasons),
        "type_prf": type_prf(type_pairs, CATEGORIES),
        "evidence_n": len(ev),
        "evidence_exact": safe_div(sum(e for e, _ in ev), len(ev)),
        "evidence_token_f1": safe_div(sum(f for _, f in ev), len(ev)),
        "hallucination": {"rate": h_rate, "bad": h_bad, "total": h_total},
        "false_positive": {"rate": fp_rate, "fp": fp, "n_empty": n_empty},
    }


def show(name, res):
    print(f"\n=== {name}: {res['n_chunks']} chunks ===")
    print(f"JSON validity: {res['json_validity']:.3f}  {res['invalid_reasons']}")
    for c, d in res["type_prf"].items():
        print(f"{c:30s} P {d['precision']:.2f}  R {d['recall']:.2f}  F1 {d['f1']:.2f}"
              f"  (tp {d['tp']} fp {d['fp']} fn {d['fn']})")
    print(f"Evidence (n={res['evidence_n']}): exact {res['evidence_exact']:.2f}, "
          f"token F1 {res['evidence_token_f1']:.2f}")
    h, f = res["hallucination"], res["false_positive"]
    print(f"Hallucinated evidence: {h['bad']}/{h['total']} = {h['rate']:.3f}")
    print(f"False positives on empty chunks: {f['fp']}/{f['n_empty']} = {f['rate']:.3f}")
    print(f"Empty-evidence entries: {res['empty_evidence_entries']}")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    contexts = load_contexts()
    out = {}
    for name, subset in [("ALL", rows),
                         ("NO CUT SPAN", [r for r in rows if not r["has_cut_span"]])]:
        out[name] = score(subset, contexts)
        show(name, out[name])
    json.dump(out, open(path.with_suffix(".scores.json"), "w"), indent=2)
    suffix = ".lenient.scores.json" if DROP_EMPTY else ".scores.json"
    json.dump(out, open(path.with_suffix(suffix), "w"), indent=2)