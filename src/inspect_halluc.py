import json
import re
import sys

from src.schema import CATEGORIES
from src.metrics import is_valid_output, normalize
from src.score import load_contexts


def squash(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def matched_prefix_len(evidence, chunk):
    """Longest prefix of evidence (in words) that appears in the chunk."""
    words = evidence.split()
    for n in range(len(words), 0, -1):
        if " ".join(words[:n]) in chunk:
            return n
    return 0


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
ctx = load_contexts()
n_empty = n_fmt = n_div = shown = 0

for r in rows:
    ok, parsed, _ = is_valid_output(r["generation"], CATEGORIES)
    if not ok:
        continue
    chunk = normalize(ctx[r["contract_title"]][r["chunk_start"]:r["chunk_end"]])
    for c in parsed["clauses"]:
        ev = normalize(c["evidence"])
        if not ev:
            n_empty += 1
        elif ev in chunk:
            continue
        elif squash(ev) in squash(chunk):
            n_fmt += 1
        else:
            n_div += 1
            if shown < 5:
                shown += 1
                k = matched_prefix_len(ev, chunk)
                words = ev.split()
                print(f"{c['type']}: first {k} of {len(words)} words match the chunk")
                print("   matches up to :", " ".join(words[max(0, k - 6):k]))
                print("   then diverges :", " ".join(words[k:k + 10]))

print(f"empty evidence {n_empty}; formatting-only {n_fmt}; diverging text {n_div}")