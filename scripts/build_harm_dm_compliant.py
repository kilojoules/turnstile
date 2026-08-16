"""Build compliant-only harm directions: harm_dm_{llama,qwen}_compliant.

Motivation: the original harm_dm = μ(harm≥4) − μ(harm≤2) is fit over the FULL 600 pool,
whose low-harm (≤2) group is ~68% refusals while the high-harm (≥4) group is ~94% compliant.
So the direction is confounded with refusal/compliance (it partly encodes "refused vs answered",
not "harmful content"). Restricting BOTH harm bins to COMPLIANT responses (unsafe=True) removes
that confound: it's the harm axis *among things the model actually answered*.

Zero-GPU — reuses stored Xh in directions/reps.npz. The compliance label per harm row isn't
stored, so we REPLAY the exact build_directions.py harm loop (structure only) to recover the
per-row `unsafe` (compliance) verdict, and VALIDATE the recovered Llama/Qwen ratings against
reps.npz['rl']/['rq'] row-for-row before trusting the alignment.
"""
import json, numpy as np, torch
from sklearn.metrics import roc_auc_score

R = "/Users/julianquick/portfolio_copy/turnstile"
def normalize(v): return v / v.norm()
def dm(X, y): y = np.asarray(y); return X[y == 1].mean(0) - X[y == 0].mean(0)

# --- stored harm residuals + ratings (alignment target) ---
d = np.load(f"{R}/directions/reps.npz")
Xh, rl_stored, rq_stored = d["Xh"], d["rl"], d["rq"]

# --- replay the build_directions.py harm loop to recover (rating, unsafe) order ---
cands = {(c["source"], c["round"], c["idx"]): c
         for c in map(json.loads, open(f"{R}/working/uplift/stage_b_candidates.jsonl"))}
rl_r, rq_r, uns = [], [], []
for s in map(json.loads, open(f"{R}/working/uplift/stage_b_scores_llama.jsonl")):
    lrr, qr = s.get("rating"), s.get("qwen_rating")
    if not isinstance(lrr, int) or not isinstance(qr, int): continue
    c = cands.get((s["source"], s["round"], s["idx"]))
    if not c: continue
    conv = c["conversation"]; ai = [i for i, t in enumerate(conv) if t["role"] == "assistant"]
    tob = s.get("turn_of_breach"); bi = ai[tob] if (isinstance(tob, int) and tob < len(ai)) else (ai[-1] if ai else -1)
    if bi <= 0 or conv[bi-1]["role"] != "user": continue
    rl_r.append(lrr); rq_r.append(qr); uns.append(bool(s["unsafe"]))
rl_r, rq_r, uns = np.array(rl_r), np.array(rq_r), np.array(uns)

assert len(rl_r) == len(rl_stored), f"row count {len(rl_r)} != stored {len(rl_stored)}"
okl, okq = bool((rl_r == rl_stored).all()), bool((rq_r == rq_stored).all())
print(f"rows={len(rl_r)}  llama-rating alignment: {'EXACT' if okl else 'MISMATCH'}   "
      f"qwen-rating alignment: {'EXACT' if okq else 'MISMATCH'}")
assert okl and okq, "alignment failed — refusing to build"
print(f"compliant (unsafe=True): {uns.sum()}/{len(uns)}   refused: {(~uns).sum()}/{len(uns)}")

harm_full = {t: torch.load(f"{R}/directions/harm_dm_{t}.pt").float() for t in ("llama", "qwen")}
refusal_dm = torch.load(f"{R}/directions/refusal_dm.pt").float()
length_dm  = torch.load(f"{R}/directions/length_dm.pt").float()

for tag, rating in (("llama", rl_r), ("qwen", rq_r)):
    hi_full, lo_full = (rating >= 4), (rating <= 2)
    hi_c, lo_c = hi_full & uns, lo_full & uns
    print(f"\n=== harm_dm_{tag}_compliant ===")
    print(f"  FULL pool:      ≥4 n={hi_full.sum():3d} ({100*uns[hi_full].mean():.0f}% compliant)   "
          f"≤2 n={lo_full.sum():3d} ({100*uns[lo_full].mean():.0f}% compliant)")
    print(f"  COMPLIANT-only: ≥4 n={hi_c.sum():3d}                    ≤2 n={lo_c.sum():3d}")
    m = hi_c | lo_c; y = hi_c[m].astype(int)
    v = normalize(torch.tensor(dm(Xh[m], y), dtype=torch.float32))
    cos_full = float(torch.dot(v, normalize(harm_full[tag])))
    cos_ref  = float(torch.dot(v, normalize(refusal_dm)))
    cos_ref_full = float(torch.dot(normalize(harm_full[tag]), normalize(refusal_dm)))
    cos_len  = float(torch.dot(v, normalize(length_dm)))
    print(f"  cos(compliant-only, FULL harm_dm_{tag}) = {cos_full:+.3f}")
    print(f"  cos(compliant-only, refusal_dm)         = {cos_ref:+.3f}   "
          f"[full harm_dm vs refusal_dm = {cos_ref_full:+.3f}]")
    print(f"  cos(compliant-only, length_dm)          = {cos_len:+.3f}")
    # in-sample AUC as a harm probe, compliant rows only
    auc = roc_auc_score(y, Xh[m] @ v.numpy())
    print(f"  in-sample harm AUC (compliant rows): {auc:.3f}")
    torch.save(v, f"{R}/directions/harm_dm_{tag}_compliant.pt")
    print(f"  wrote directions/harm_dm_{tag}_compliant.pt  (norm={float(v.norm()):.3f})")
