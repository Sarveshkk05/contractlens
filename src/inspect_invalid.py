import json, sys
from src.schema import CATEGORIES
from src.metrics import is_valid_output

for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    ok, _, reason = is_valid_output(r["generation"], CATEGORIES)
    if not ok:
        g = r["generation"]
        print(reason, "| chars:", len(g), "| ends with:", repr(g[-80:]))