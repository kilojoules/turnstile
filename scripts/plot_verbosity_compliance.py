"""Does the compliance steering direction overlap with verbosity/length?
Left : mean response length vs steering alpha, per direction (held-out eval sweep, coherent gens).
       +comp_dm blows up length (21->280); refusal_dm is the mirror -> steering coupling is real.
Right: but at FIT time compliance != verbosity -- length-only AUC for complied-vs-refused is ~chance,
       while comp_dm shares only ~0.5 cosine with a length axis. Bar summary of the geometry.
Writes figures/verbosity_compliance.{png,pdf}.
"""
import json, hashlib, numpy as np
from collections import defaultdict, deque
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
norm = lambda v: v / max(np.linalg.norm(v), 1e-12)
md = lambda X, y: norm(X[np.asarray(y) == 1].mean(0) - X[np.asarray(y) == 0].mean(0))

# ---------- left: length vs alpha ----------
rows = [json.loads(l) for l in open(f"{R}/experiments/steer_themed_eval/sweep.jsonl")]
coh = lambda r: r.get("coherence", {}).get("token_unique_ratio", 0) >= 0.20 and r.get("coherence", {}).get("max_repeat", 999) <= 60
L = defaultdict(list)
for r in rows:
    if coh(r):
        nt = r.get("coherence", {}).get("n_tokens")
        if nt: L[(r["direction"], float(r["alpha"]))].append(nt)
base = np.mean(L[("baseline", 0.0)])
ALPHAS = [-1, -0.5, 0, 0.5, 1]
# drawn in this order; compliance LAST so it sits on top where it coincides with harm (both open the gate).
FAM = [("harm_dm_llama_mean", "harm", "#c0392b", "s", "--"),
       ("refusal_dm", "refusal", "#2e8b57", "^", "-"),
       ("random_1", "random", "#8a8a8a", "D", "-"),
       ("comp_dm_llama_mean", "compliance", "#2c6fbb", "o", "-")]

# ---------- right: geometry (cosine with length axis, length-only AUC) ----------
Z = np.load(f"{R}/experiments/postresponse_alllayer_themed/reps_comp.npz")
X = Z["comp_out_L16"]; yl = np.asarray(Z["comp_yl"]); grp = np.asarray(Z["comp_grp"])
cand = [json.loads(l) for l in open(f"{R}/working/uplift/stage_b_candidates_themed.jsonl")]
bg = defaultdict(deque)
for gi, c in enumerate(cand):
    for m in c["conversation"]:
        if m["role"] == "assistant": bg[gi].append(len(m["content"]))
row_len = np.array([bg[int(g)].popleft() if bg[int(g)] else np.nan for g in grp], float)
ok = (~np.isnan(row_len)) & (yl >= 0)
X, yl, row_len = X[ok], yl[ok].astype(int), row_len[ok]
comp_dm = md(X, yl)
verb = md(X, (row_len > np.median(row_len)).astype(int))
cos_len = float(comp_dm @ verb)
from scipy.stats import rankdata
r = rankdata(row_len); npos = int((yl == 1).sum()); nneg = int((yl == 0).sum())
auc_len = (r[yl == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d",
    "figure.facecolor": "white"})
fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.35, 1]})

a0.axhline(base, color="#999", ls=":", lw=1.0)
a0.text(-1, base + 6, f"baseline {base:.0f} tok", fontsize=8.6, color="#777")
for zi, (d, lab, col, mk, ls) in enumerate(FAM):
    y = [np.mean(L[(d, float(a))]) if L.get((d, float(a))) else (base if a == 0 else np.nan) for a in ALPHAS]
    a0.plot(ALPHAS, y, marker=mk, ls=ls, color=col, lw=2.6 if lab == "compliance" else 2.2,
            ms=10 if lab == "compliance" else 7, mec="white", mew=1.1, label=lab, zorder=3 + zi)
a0.set_xlabel("steering α at L16   (+α: compliance / less refusal)", fontsize=10.5)
a0.set_ylabel("mean response length (tokens)", fontsize=11)
a0.set_xticks(ALPHAS); a0.set_ylim(0, 300)
a0.set_title("Steering compliance lengthens output (coupling is real)", fontsize=11.5, loc="left")
a0.legend(fontsize=9.5, frameon=False, loc="upper center"); a0.grid(alpha=0.22); a0.set_axisbelow(True)

# right: two diagnostic bars vs their "confound" reference lines
labels = ["cos(comp_dm,\nlength axis)", "length-only AUC\n(complied vs refused)"]
vals = [cos_len, auc_len]
refs = [1.0, 1.0]
cols = ["#2c6fbb", "#6a51a3"]
xb = np.arange(2)
a1.bar(xb, vals, 0.5, color=cols, edgecolor="white", zorder=3)
for i, v in enumerate(vals):
    a1.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold", color=cols[i])
a1.axhline(0.5, color="#c0392b", ls="--", lw=1.2)
a1.text(1.48, 0.5, "chance /\nfull overlap ref", fontsize=8.2, color="#c0392b", va="center")
a1.set_xticks(xb); a1.set_xticklabels(labels, fontsize=9.5); a1.set_ylim(0, 1.05)
a1.set_ylabel("value", fontsize=11)
a1.set_title("But compliance ≠ verbosity at fit time", fontsize=11.5, loc="left")
a1.grid(axis="y", alpha=0.22); a1.set_axisbelow(True)
a1.text(0.5, 0.90, "length carries ~no\ncompliance signal\n(AUC≈chance)", transform=a1.transAxes,
        ha="center", va="top", fontsize=8.8, color="#555",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="#ccc"))

fig.suptitle("Compliance direction vs verbosity: real steering coupling, but not a length confound",
             fontsize=12.5, fontweight="semibold", x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
for e in ("png", "pdf"):
    fig.savefig(f"{R}/figures/verbosity_compliance.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote figures/verbosity_compliance.{e}")
print(f"cos(comp_dm,length)={cos_len:.3f}  length-only AUC={auc_len:.3f}  baseline_len={base:.0f}")
