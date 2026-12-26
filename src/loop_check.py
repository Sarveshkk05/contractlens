import json, re
from src.schema import CATEGORIES
from src.metrics import is_valid_output

for l in open("data/predictions/val_preds_ft.jsonl", encoding="utf-8"):
    r = json.loads(l)
    g = r["generation"]
    if is_valid_output(g, CATEGORIES)[0]:
        continue
    m = re.search(r"(?:\\n){10,}", g)          # a run of literal \n escapes
    pos = m.start() if m else len(g)
    print("loop starts at char", pos, "of", len(g),
          "| clauses closed before it:", g[:pos].count('"type"'))
    print("   context:", repr(g[max(0, pos - 200):pos + 30]))