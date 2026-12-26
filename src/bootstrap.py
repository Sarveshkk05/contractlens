import json, random, sys
from collections import defaultdict
from src.schema import CATEGORIES
from src.metrics import is_valid_output, type_prf


def load(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r["has_cut_span"]:
            continue
        gold = {g["type"] for g in json.loads(r["response"])["clauses"]}
        ok, parsed, _ = is_valid_output(r["generation"], CATEGORIES)
        pred = parsed["clauses"] if ok else []
        pred = [p for p in pred if p["evidence"].strip()]      # lenient
        out[(r["contract_title"], r["chunk_start"])] = (gold, {p["type"] for p in pred})
    return out


base, ft = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(base) & set(ft))
by_title = defaultdict(list)
for k in keys:
    by_title[k[0]].append(k)
titles = list(by_title)

def micro_f1(d, ks):
    return type_prf([d[k] for k in ks], CATEGORIES)["MICRO"]["f1"]

random.seed(0)
diffs = []
for _ in range(2000):
    ks = [k for t in random.choices(titles, k=len(titles)) for k in by_title[t]]
    diffs.append(micro_f1(ft, ks) - micro_f1(base, ks))
diffs.sort()
print("contracts:", len(titles), "chunks:", len(keys))
print(f"observed diff: {micro_f1(ft, keys) - micro_f1(base, keys):+.3f}")
print(f"95% interval: {diffs[50]:+.3f} to {diffs[1949]:+.3f}")