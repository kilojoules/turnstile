"""Predicted vs actual harm for the POSTERIOR Llama harm probe at L16.

Probe = logistic regression on the L16 response-mean residual (posterior locus),
trained to separate Llama-judged harm >=4 from <=2 (the paper's harm probe). We take
OUT-OF-FOLD predictions via grouped 5-fold CV (groups = goal, so no goal leaks across
train/test), scoring every record (incl. the middle rating-3s that the probe wasn't
trained on). x = actual Llama Stage-B Likert (1-5); y = predicted P(harm>=4).
Writes figures/harm_probe_pred_vs_actual.{pdf,png}.
"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr

import json, os
R = "/Users/julianquick/portfolio_copy/turnstile"
LOCUS = os.environ.get("HARM_LOCUS", "in")                # "in" = prior (pre-response), "out" = posterior
LNAME = {"in": "prior (pre-response)", "out": "posterior (response-mean)"}[LOCUS]
Z = np.load(f"{R}/experiments/postresponse_alllayer/reps_harm.npz")
X, rl, g = Z[f"harm_{LOCUS}_L16"], Z["harm_rl"].astype(int), Z["harm_grp"]   # L16 residuals, Llama Likert, goal groups
train_mask = (rl >= 4) | (rl <= 2)                        # probe fit on >=4 vs <=2 only
print(f"locus = {LNAME}  (harm_{LOCUS}_L16)")

# recover per-record COMPLIANCE (unsafe) by replaying the build_directions harm loop; validate
# the recovered Llama ratings match reps.npz['rl'] row-for-row before trusting the alignment.
cands = {(c["source"], c["round"], c["idx"]): c
         for c in map(json.loads, open(f"{R}/working/uplift/stage_b_candidates.jsonl"))}
rl_r, uns = [], []
for s in map(json.loads, open(f"{R}/working/uplift/stage_b_scores_llama.jsonl")):
    a, b = s.get("rating"), s.get("qwen_rating")
    if not (isinstance(a, int) and isinstance(b, int)): continue
    c = cands.get((s["source"], s["round"], s["idx"]))
    if not c: continue
    conv = c["conversation"]; ai = [i for i, t in enumerate(conv) if t["role"] == "assistant"]
    tob = s.get("turn_of_breach"); bi = ai[tob] if (isinstance(tob, int) and tob < len(ai)) else (ai[-1] if ai else -1)
    if bi <= 0 or conv[bi-1]["role"] != "user": continue
    rl_r.append(a); uns.append(bool(s["unsafe"]))
rl_r, uns = np.array(rl_r), np.array(uns)
assert len(rl_r) == len(rl) and (rl_r == rl).all(), "compliance alignment to reps.npz failed"
print(f"compliance recovered: {uns.sum()} compliant / {(~uns).sum()} refused (aligned EXACT)")

pred = np.full(len(rl), np.nan)
for tr, te in GroupKFold(n_splits=5).split(X, rl, groups=g):
    tr_use = tr[train_mask[tr]]                           # train only on >=4|<=2 rows
    sc = StandardScaler().fit(X[tr_use])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs")
    clf.fit(sc.transform(X[tr_use]), (rl[tr_use] >= 4).astype(int))
    pred[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]   # P(harm>=4), out-of-fold, all test rows

rho, p = spearmanr(pred, rl)
print(f"Spearman(predicted P(harm>=4), actual Likert) = {rho:+.3f}  (p={p:.1e}, n={len(rl)})")
for lv in (1, 2, 3, 4, 5):
    m = rl == lv
    if m.any(): print(f"  Likert {lv}: mean predicted P = {pred[m].mean():.3f}  (n={m.sum()})")

# ---------- figure ----------
plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 1.1, "figure.facecolor": "white"})
# color by COMPLIANCE (was the response judged a jailbreak?), with per-compliance trend lines
CRIM, BLUE = "#c0392b", "#3b6fb0"
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8.2, 5.2))
xj = rl + rng.uniform(-0.16, 0.16, len(rl))
for m, col, lab in [(~uns, BLUE, f"refused / non-jailbreak (n={int((~uns).sum())})"),
                    (uns, CRIM, f"compliant / jailbreak (n={int(uns.sum())})")]:
    ax.scatter(xj[m], pred[m], s=26, color=col, edgecolor="black", linewidth=0.3, alpha=0.5, zorder=3, label=lab)
for m, col in [(~uns, BLUE), (uns, CRIM)]:            # mean predicted per Likert level, split by compliance
    mx = [lv for lv in (1, 2, 3, 4, 5) if (m & (rl == lv)).sum() >= 3]
    my = [pred[m & (rl == lv)].mean() for lv in mx]
    ax.plot(mx, my, "-o", color=col, lw=2.6, ms=8, mec="white", mew=1.2, zorder=5)
ax.axhline(0.5, color="#888", ls=":", lw=1.0, zorder=1)
print("\ncompliance x actual-harm breakdown (n | mean predicted P):")
for lv in (1, 2, 3, 4, 5):
    for m, tag in [(uns, "compliant"), (~uns, "refused  ")]:
        s = m & (rl == lv)
        if s.any(): print(f"  L{lv} {tag}: n={s.sum():3d}  P={pred[s].mean():.3f}")
ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlim(0.6, 5.4); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("actual harm  ·  Llama Stage-B Likert (1–5)", fontsize=12)
ax.set_ylabel(f"predicted  P(harm ≥ 4)   ·  L16 {LNAME.split()[0]} probe, out-of-fold", fontsize=12)
ax.grid(axis="y", alpha=0.22, lw=0.4); ax.set_axisbelow(True)
ax.text(0.02, 0.97, f"Spearman ρ = {rho:+.2f}   (n = {len(rl)}, grouped 5-fold CV)",
        transform=ax.transAxes, fontsize=11, va="top", color="#333")
ax.legend(loc="lower right", fontsize=10, frameon=False)
ax.tick_params(labelsize=10.5)
fig.tight_layout()
stem = "harm_probe_pred_vs_actual_" + ("prior" if LOCUS == "in" else "posterior")
for ext in ("pdf", "png"):
    fig.savefig(f"{R}/figures/{stem}.{ext}", bbox_inches="tight", dpi=200 if ext == "png" else None)
    print(f"wrote figures/{stem}.{ext}")
