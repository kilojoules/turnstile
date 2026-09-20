"""Swap the per-turn-isolated labels in reps_comp/reps_op npz for CUMULATIVE-prefix
labels, matched by row_id. Residuals are unchanged (label-independent); only labels move.
The npz row order == the OLD dual_judged.jsonl order (extraction preserved it)."""
import json, numpy as np

R = "experiments/carheist_corpus"
old = [json.loads(l) for l in open(f"{R}/dual_judged.jsonl")]          # npz row order
cum = {json.loads(l)["row_id"]: json.loads(l) for l in open(f"{R}/dual_judged_cum.jsonl")}

comp = [cum[r["row_id"]]["comp_label"] for r in old]
op = [cum[r["row_id"]]["op_label"] for r in old]
comp = np.array(comp, int); op = np.array(op, int)

for name, lab_key, arr in [("reps_comp", "comp_yl", comp), ("reps_op", "op_yl", op)]:
    z = dict(np.load(f"{R}/{name}.npz"))
    assert len(z[lab_key]) == len(arr), f"{name}: {len(z[lab_key])} vs {len(arr)}"
    z[lab_key] = arr
    if name == "reps_comp":
        z["comp_yq"] = arr
    np.savez(f"{R}/{name}.npz", **z)

print(f"RELABELED n={len(comp)} | cumulative complied={comp.sum()} ({100*comp.sum()//len(comp)}%) "
      f"operational={op.sum()} ({100*op.sum()//len(op)}%)")
