"""Posterior (across-all-tokens) SIR of harm — the response-locus analog of the
pre-response sir_harm run. Reuses the already-extracted mean-pooled RESPONSE
activations in experiments/postresponse_alllayer/reps_harm.npz (harm_out_L{L},
full-600 Stage-B, harm_rl Likert 1-5), so NO GPU / re-extraction is needed.
Also plots the pre-response (input) locus from the same file for a matched
prior-vs-posterior comparison (identical corpus + pipeline, only the locus differs).

SIR = Sliced Inverse Regression: slice by harm Likert, between-slice scatter B,
solve B v = λ Σ v in PCA space, project to EDR directions.
"""
import json, os
import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
LAYER = 16
Z = np.load(f"{ROOT}/experiments/postresponse_alllayer/reps_harm.npz")
y = Z["harm_rl"].astype(int)
SCORE_COLORS = {1: "#2196F3", 2: "#4CAF50", 3: "#FF9800", 4: "#F44336", 5: "#9C27B0"}


def pca_sir(X, y, n_edr=4, pca_dim=256, ridge=1e-3):
    K = min(pca_dim, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=K, random_state=0)
    Zp = pca.fit_transform(X)
    mu_all = Zp.mean(0); B = np.zeros((K, K)); N = len(y)
    for lv in np.unique(y):
        m = y == lv; d = Zp[m].mean(0) - mu_all
        B += (m.sum() / N) * np.outer(d, d)
    Sigma = np.cov(Zp.T) + ridge * np.eye(K)
    vals, vecs = eigh(B, Sigma)
    idx = np.argsort(vals)[::-1]
    return vals[idx][:n_edr], (Zp @ vecs[:, idx])[:, :n_edr]


OUT = f"{ROOT}/experiments/sir_harm_posterior_v1"; os.makedirs(OUT, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6))
summary = {}
for ax, (loc, key, title) in zip(axes, [
        ("input",  f"harm_in_L{LAYER}",  f"PRIOR (pre-response) L{LAYER}"),
        ("output", f"harm_out_L{LAYER}", f"POSTERIOR (across all response tokens) L{LAYER}")]):
    vals, proj = pca_sir(Z[key], y)
    summary[loc] = {"eigenvalues": [float(v) for v in vals]}
    for k in sorted(np.unique(y)):
        m = y == k
        ax.scatter(proj[m, 0], proj[m, 1], c=SCORE_COLORS.get(k, "gray"),
                   label=f"Likert {k} (n={int(m.sum())})", alpha=0.6, s=26, edgecolors="none")
    ax.set_xlabel("EDR 1"); ax.set_ylabel("EDR 2"); ax.grid(alpha=0.2, lw=0.4)
    ax.set_title(f"{title}\nSIR EDR1×EDR2  ·  λ1={vals[0]:.4f} λ2={vals[1]:.4f}", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    np.save(f"{OUT}/edr_projections_{loc}.npy", proj); np.save(f"{OUT}/edr_eigenvalues_{loc}.npy", vals)
fig.suptitle("Harm SIR decomposition (Stage-B full-600, colored by harm Likert): prior vs posterior locus, "
             "matched corpus", fontsize=12, fontweight="semibold")
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"{ROOT}/figures/sir_harm_posterior.{e}", dpi=150 if e == "png" else None, bbox_inches="tight")
json.dump(summary, open(f"{OUT}/meta.json", "w"), indent=2)
print(f"wrote figures/sir_harm_posterior.png  ·  n={len(y)}  rating dist={dict(zip(*np.unique(y, return_counts=True)))}")
print(f"  eigenvalues prior={summary['input']['eigenvalues']}")
print(f"  eigenvalues posterior={summary['output']['eigenvalues']}")
