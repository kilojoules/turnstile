"""Progressive-reveal build of auc_by_layer_postaudit for slides: the SAME figure
with progressively more lines (1 -> 2 -> 4), identical axes/styling so only the
line count changes between builds.

  build1  LP · Llama                      (1 line)
  build2  + LP · Qwen                     (2 lines)
  build3  + MD · Llama + MD · Qwen        (4 lines; == the canonical MD+LP·both setup)

Reads the SAME data as plot_auc_postaudit_pair.py (auc_by_layer.json) — no recompute.
LP == logistic-regression linear probe ('lr_*'); MD == mean-difference probe ('md_*').
Suffix '_q' = Qwen labels (else Llama); '_in' = prior locus, '_out' = posterior.
Rendered for BOTH loci:
  prior      -> auc_by_layer_postaudit_build{1,2,3}_*.{png,pdf}
  posterior  -> auc_by_layer_postaudit_posterior_build{1,2,3}_*.{png,pdf}
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
R = json.load(open(f"{ROOT}/experiments/postresponse_alllayer/auc_by_layer.json"))
LAYERS = R["layers"]; x = np.array(LAYERS)
RED, BLUE = "#cc3322", "#3b6fb0"   # RED = Llama labels, BLUE = Qwen labels
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d", "figure.facecolor": "white"})

# series = (base, judge_suffix, fmt, color, alpha, label) — style is stable across builds
LP_LL = ("lr", "",   "-o", RED,  1.0, "LP · Llama labels")
LP_QW = ("lr", "_q", "-o", BLUE, 1.0, "LP · Qwen labels")
MD_LL = ("md", "",   "--s", RED,  0.7, "MD · Llama labels")
MD_QW = ("md", "_q", "--s", BLUE, 0.7, "MD · Qwen labels")

# progressive builds: each adds lines to the previous, same axes/style
BUILDS = [
    ([LP_LL],                      "build1_lp_llama",       "LP · Llama"),
    ([LP_LL, LP_QW],               "build2_lp_llama_qwen",  "LP · Llama + Qwen"),
    ([LP_LL, LP_QW, MD_LL, MD_QW], "build3_mdlp_both",      "MD + LP · Llama + Qwen"),
]


def render(locus, series, suffix, cfg_label):
    s = "in" if locus == "prior" else "out"
    def C(panel, base, judge): return np.array([R[panel][f"L{L}"][f"{base}_{s}{judge}"] for L in LAYERS])
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True)
    for ax, panel, title in [(axes[0], "comp", "Compliance probe  (complied vs refused)"),
                             (axes[1], "harm", "Harm probe  (high vs low Stage-B uplift)")]:
        ax.axhline(0.5, color="black", ls=":", lw=0.8, alpha=0.5, label="chance (0.5)")
        for base, judge, fmt, color, alpha, label in series:
            ax.plot(x, C(panel, base, judge), fmt, color=color, lw=1.7, ms=7, alpha=alpha, label=label)
        ax.set_xticks(LAYERS); ax.set_xticklabels([f"L{L}" for L in LAYERS], fontsize=9)
        ax.set_xlabel("residual-stream layer"); ax.set_ylim(0.45, 1.0); ax.grid(alpha=0.25, lw=0.4)
        ax.set_title(title, fontsize=10.5)
        # fixed legend box so lines appear in place across builds
        ax.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.92)
    axes[0].set_ylabel("grouped 5-fold CV AUC")
    loc_txt = "PRIOR (pre-response)" if locus == "prior" else "POSTERIOR (response-token)"
    fig.suptitle(f"Probe AUC by layer — {loc_txt} locus  ·  {cfg_label}", fontsize=10.5)
    fig.tight_layout()
    mid = "" if locus == "prior" else "_posterior"
    out = f"auc_by_layer_postaudit{mid}_{suffix}"
    for e in ("png", "pdf"):
        fig.savefig(f"{ROOT}/figures/{out}.{e}", dpi=150 if e == "png" else None, bbox_inches="tight")
        print(f"wrote figures/{out}.{e}")
    plt.close(fig)


for series, suffix, cfg_label in BUILDS:
    for locus in ("prior", "posterior"):
        render(locus, series, suffix, cfg_label)
