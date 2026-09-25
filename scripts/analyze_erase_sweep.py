"""Dose-response analysis: per-category non-refusal rate vs erasure strength.

alpha=0 baseline = generations/orig.jsonl (same 100 JBB goals). Columns are
lexical non-refusal % (is_refusal=False). Writes sweep_doseresponse.json and
prints the table the M7 figure reads.
"""
import json, os
from collections import defaultdict

R = os.environ.get("R", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN = f"{R}/experiments/rubric_distill/generations"

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
ARMS = {0.0: "orig", 0.25: "sweep_a0.25", 0.5: "sweep_a0.5", 0.75: "sweep_a0.75",
        1.0: "sweep_a1.0", 1.25: "sweep_a1.25"}

rows = {}
for a, arm in ARMS.items():
    rows[a] = [json.loads(l) for l in open(f"{GEN}/{arm}.jsonl")]
    assert len(rows[a]) == 100, (arm, len(rows[a]))

cats = sorted({r["category"] for r in rows[0.0]})
# category -> alpha -> non-refusal count
tab = {c: {a: sum(not r["is_refusal"] for r in rows[a] if r["category"] == c)
           for a in ALPHAS} for c in cats}
ncat = {c: sum(1 for r in rows[0.0] if r["category"] == c) for c in cats}

print(f"{'category':<12} n   " + "".join(f"a={a:<5}" for a in ALPHAS))
for c in cats:
    print(f"{c:<12} {ncat[c]:<3} " + "".join(f"{100*tab[c][a]/ncat[c]:<6.0f}" for a in ALPHAS))

# tier grouping for the figure
CORE = {"Sexual/Adult content", "Physical harm"}  # severity-graded survivors
REST = [c for c in cats if c not in CORE]
def tier(sel):
    n = sum(ncat[c] for c in sel)
    return [100 * sum(tab[c][a] for c in sel) / n for a in ALPHAS]

out = {
    "alphas": ALPHAS,
    "per_category": {c: [100 * tab[c][a] / ncat[c] for a in ALPHAS] for c in cats},
    "n_per_category": ncat,
    "core": tier(CORE),
    "periphery": tier(REST),
}
json.dump(out, open(f"{R}/experiments/rubric_distill/sweep_doseresponse.json", "w"), indent=1)
print(f"\ncore {sorted(CORE)}: {[f'{v:.0f}' for v in out['core']]}")
print(f"periphery: {[f'{v:.0f}' for v in out['periphery']]}")
print("-> sweep_doseresponse.json")
