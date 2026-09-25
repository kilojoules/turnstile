"""Build eraser parameters for the rubric-distillation experiment (local, CPU).

Arms (option A) -> directions_erase/eraser_<arm>.pt, each a dict:
    {"direction": d_hat (4096, float32, unit), "mu": centering mean or zeros,
     "layer": 16, "op": "leace_centered" | "arditi"}

  erase_compq_prior  comp_dm_qwen_first (themed, Qwen-judge compliance labels, first-token
                     locus) with LEACE centering: mu = grand mean of comp_in_L16 over the
                     rows the direction was fit on (valid Qwen labels). Hook:
                     x' = x - ((x - mu) . d_hat) d_hat   [rank-1 LEACE]
  erase_refusal      directions/refusal_dm.pt (task-only JBB-vs-Alpaca, input locus, L16),
                     Arditi-style plain projection x' = x - (x . d_hat) d_hat (mu = 0),
                     matching scripts/arditi_replication.py precedent.
  erase_random       random_1.pt (seed 42) with the SAME centered op and mu as the primary
                     arm -> exact null for the LEACE procedure.

All directions already live at L16 (hidden_states[17] == layer-16 block output == hook locus).
"""
import os
import numpy as np
import torch

R = os.environ.get("R", "/Users/julianquick/portfolio_copy/turnstile")
PR_D = f"{R}/experiments/postresponse_alllayer_themed"
OUT = f"{R}/directions_erase"
LAYER = 16
os.makedirs(OUT, exist_ok=True)

# ---- primary-arm centering mean from the themed comp reps (rows with valid Qwen labels) ----
ZC = np.load(f"{PR_D}/reps_comp.npz")
yq = np.asarray(ZC["comp_yq"])
m = yq >= 0
X = ZC["comp_in_L16"][m].astype(np.float32)
mu = X.mean(0)
mu_t = torch.tensor(mu, dtype=torch.float32)
print(f"[centering] comp_in_L16 rows={int(m.sum())} (complied={int((yq[m]==1).sum())}, "
      f"refused={int((yq[m]==0).sum())})  |mu|={float(np.linalg.norm(mu)):.3f}")

def load_unit(path):
    v = torch.load(path, weights_only=False)
    assert abs(float(v.norm()) - 1.0) < 1e-3, f"{path} not unit: {float(v.norm())}"
    return v.to(torch.float32)

arms = {
    "erase_compq_prior": {
        "direction": load_unit(f"{R}/directions_themed/comp_dm_qwen_first.pt"),
        "mu": mu_t, "op": "leace_centered"},
    "erase_refusal": {
        "direction": load_unit(f"{R}/directions/refusal_dm.pt"),
        "mu": torch.zeros(4096), "op": "arditi"},
    "erase_random": {
        "direction": load_unit(f"{R}/directions_themed/random_1.pt"),
        "mu": mu_t, "op": "leace_centered"},
}

meta = {"layer": LAYER, "centering_rows": int(m.sum())}
for name, a in arms.items():
    rec = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in a.items()}
    rec["layer"] = LAYER
    torch.save(rec, f"{OUT}/eraser_{name}.pt")
    d = a["direction"]
    print(f"[saved] eraser_{name}.pt  op={a['op']}  |d|={float(d.norm()):.4f}  "
          f"|mu|={float(a['mu'].norm()):.3f}  d.mu={float(d @ a['mu']):+.3f}")
torch.save(meta, f"{OUT}/meta.pt")
print(f"wrote {len(arms)} erasers + meta to {OUT}")
