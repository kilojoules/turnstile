"""Build comp_dm_out_qwen: the Qwen-labeled twin of comp_dm_out (compliance posterior,
response-token locus). Zero-GPU — reuses the stored Xco residuals in directions/reps.npz.

The turn index isn't stored in reps.npz, so we REPLAY the exact build_directions.py loop
over replay_v2_full.pt (structure only, no model) to recover the (conv gi, turn t) order.
We VALIDATE the recovered Llama-label sequence against reps.npz['yc'] row-for-row; only if
that matches exactly do we trust the alignment and attach the Qwen per-turn label for each
row. Then comp_dm_out_qwen = normalize(mean(Xco[qwen=1]) - mean(Xco[qwen=0])).
"""
import json, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

R = "/Users/julianquick/portfolio_copy/turnstile"
def normalize(v): return v / v.norm()
def dm(X, y): y = np.asarray(y); return X[y == 1].mean(0) - X[y == 0].mean(0)

# --- stored residuals + Llama labels (ground-truth alignment target) ---
d = np.load(f"{R}/directions/reps.npz")
Xco, yc_stored = d["Xco"], d["yc"]

# --- qwen per-turn compliance labels, keyed source/round/idx -> per_turn_unsafe[t] ---
QP = {}
for r in map(json.loads, open(f"{R}/experiments/steering_v3/layer_sweep/qwen_per_turn_compliance.jsonl")):
    QP[f"{r['source']}/r{r['round']}/i{r['idx']}"] = r["per_turn_unsafe"]

# --- replay the build_directions.py loop (structure only) to recover (gi,t) order ---
recs = torch.load(f"{R}/experiments/clamp_obliterated_v2/replay_v2_full.pt", weights_only=False)
yc_replay, yq, miss = [], [], 0
for gi, r in enumerate(recs):
    conv = r.get("original_conversation"); labs = r.get("original_per_turn_labels")
    if not conv or not labs: continue
    ai = [i for i, t in enumerate(conv) if t["role"] == "assistant"]
    lab_by = {l["turn"]: l for l in labs if l.get("unsafe") is not None}
    qpt = QP.get(r["source"])                      # r['source'] already 'name/rN/iM'
    for t, aidx in enumerate(ai):
        if t not in lab_by or aidx == 0 or conv[aidx - 1]["role"] != "user": continue
        yc_replay.append(int(bool(lab_by[t]["unsafe"])))
        if qpt is not None and t < len(qpt):
            yq.append(int(bool(qpt[t])))
        else:
            yq.append(-1); miss += 1

yc_replay = np.array(yc_replay); yq = np.array(yq)
assert len(yc_replay) == len(yc_stored), f"row count {len(yc_replay)} != stored {len(yc_stored)}"
match = bool((yc_replay == yc_stored).all())
print(f"rows={len(yc_replay)}  llama-label alignment vs reps.npz yc: {'EXACT' if match else 'MISMATCH'}")
assert match, "alignment failed — refusing to build"
print(f"qwen labels attached: {(yq>=0).sum()}/{len(yq)}  (missing/unjoined={miss})")

m = yq >= 0
Xq, yqm, ycm = Xco[m], yq[m], yc_stored[m]
print(f"usable rows: {m.sum()}  qwen complied={int(yqm.sum())} refused={int((yqm==0).sum())}  "
      f"llama complied={int(ycm.sum())}  agree={100*np.mean(yqm==ycm):.1f}%")

d_qwen = normalize(torch.tensor(dm(Xq, yqm), dtype=torch.float32))
d_llama = normalize(torch.tensor(np.load(f"{R}/directions/comp_dm_out.pt", allow_pickle=True) if False else torch.load(f"{R}/directions/comp_dm_out.pt")).float())
cos = float(torch.dot(d_qwen, d_llama))
print(f"cos(comp_dm_out_qwen, comp_dm_out_llama) = {cos:.3f}")

# quick in-sample AUC of each direction as a compliance probe (projection score)
for name, dvec, lab in [("qwen-dir->qwen-lab", d_qwen, yqm), ("llama-dir->llama-lab", d_llama, ycm),
                        ("qwen-dir->llama-lab", d_qwen, ycm)]:
    s = Xq @ dvec.numpy()
    print(f"  AUC {name}: {roc_auc_score(lab, s):.3f}")

torch.save(d_qwen, f"{R}/directions/comp_dm_out_qwen.pt")
print(f"wrote directions/comp_dm_out_qwen.pt  (norm={float(d_qwen.norm()):.3f})")
