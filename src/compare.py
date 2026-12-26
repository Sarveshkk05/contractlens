import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = sys.argv[1] if len(sys.argv) > 1 else "val"

SUB = "NO CUT SPAN"
FILES = {
    "baseline (lenient)": f"results/{P}_preds_base.lenient.scores.json",
    "baseline (strict)": f"results/{P}_preds_base.scores.json",
    "fine-tuned (lenient)": f"results/{P}_preds_ft.lenient.scores.json",
    "fine-tuned (strict)": f"results/{P}_preds_ft.scores.json",
}
res = {k: json.load(open(ROOT / p))[SUB] for k, p in FILES.items()}

print(f"Subset: {SUB}\n")
print(f"{'':22s}" + "".join(f"{k:>22s}" for k in res))
def line(name, fn):
    print(f"{name:22s}" + "".join(f"{fn(v):>22s}" for v in res.values()))

line("JSON validity", lambda v: f"{v['json_validity']:.3f}")
line("micro precision", lambda v: f"{v['type_prf']['MICRO']['precision']:.2f}")
line("micro recall", lambda v: f"{v['type_prf']['MICRO']['recall']:.2f}")
line("micro F1", lambda v: f"{v['type_prf']['MICRO']['f1']:.2f}")
line("evidence exact", lambda v: f"{v['evidence_exact']:.2f}")
line("evidence token F1", lambda v: f"{v['evidence_token_f1']:.2f}")
line("non-verbatim", lambda v: f"{v['hallucination']['bad']}/{v['hallucination']['total']}")
line("FP on empty chunks", lambda v: f"{v['false_positive']['fp']}/{v['false_positive']['n_empty']}")

print("\nPer-category F1 (lenient): baseline -> fine-tuned")
b = res["baseline (lenient)"]["type_prf"]
f = res["fine-tuned (lenient)"]["type_prf"]
for c in b:
    print(f"{c:30s} {b[c]['f1']:.2f} -> {f[c]['f1']:.2f}   "
          f"(recall {b[c]['recall']:.2f} -> {f[c]['recall']:.2f})")