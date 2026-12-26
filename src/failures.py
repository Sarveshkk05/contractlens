import json
import sys

from src.schema import CATEGORIES
from src.metrics import is_valid_output, normalize
from src.score import load_contexts

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
ctx = load_contexts()
cases = {k: [] for k in ["invalid", "fp_in_empty_chunk", "fp_in_positive_chunk",
                         "miss", "not_verbatim"]}

for r in rows:
    gold = json.loads(r["response"])["clauses"]
    ok, parsed, reason = is_valid_output(r["generation"], CATEGORIES)
    if not ok:
        cases["invalid"].append((r, reason, ""))
        continue
    pred = [p for p in parsed["clauses"] if p["evidence"].strip()]
    gold_types = {g["type"] for g in gold}
    pred_types = {p["type"] for p in pred}
    chunk = normalize(ctx[r["contract_title"]][r["chunk_start"]:r["chunk_end"]])
    for t in pred_types - gold_types:
        key = "fp_in_empty_chunk" if not gold else "fp_in_positive_chunk"
        ev = next(p["evidence"] for p in pred if p["type"] == t)
        cases[key].append((r, t, ev))
    for t in gold_types - pred_types:
        ev = next(g["evidence"] for g in gold if g["type"] == t)
        cases["miss"].append((r, t, ev))
    for p in pred:
        if normalize(p["evidence"]) not in chunk:
            cases["not_verbatim"].append((r, p["type"], p["evidence"]))

with open("results/failure_report.txt", "w", encoding="utf-8") as out:
    for k, v in cases.items():
        print(f"{k}: {len(v)}")
        out.write(f"\n===== {k}: {len(v)} =====\n")
        for r, t, ev in v[:6]:
            out.write(f"[{t}] has_cut_span={r['has_cut_span']} {r['contract_title'][:50]}\n")
            out.write("   " + ev[:240].replace("\n", " ") + "\n")
print("wrote results/failure_report.txt")