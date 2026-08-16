"""Slide-optimized version of fig6_refusal_monotonic_2panel_directions.

Same data + logic as plot_fig6_2panel_directions.py, but styled for projection:
large fonts, thick lines/markers, concise labels, no fine-print footnote.
Writes fig6_refusal_monotonic_2panel_directions_slides.{png,pdf} (paper figure untouched).
"""
import json, os, numpy as np
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "/Users/julianquick/portfolio_copy/turnstile"; FIG = f"{R}/figures/causal_steering"
# viridis, evenly spaced (skip the bright-yellow top) — one color per line.
# viridis is a luminance ramp, so the six lines also stay distinct in grayscale.
VIR = [plt.cm.viridis(x) for x in np.linspace(0.0, 0.82, 6)]
plt.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Helvetica Neue","Helvetica","Arial","DejaVu Sans"],
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#4d4d4d","figure.facecolor":"white",
    "font.size":18, "axes.titlesize":18, "axes.labelsize":19,
    "xtick.labelsize":15, "ytick.labelsize":15, "legend.fontsize":14.5,
})
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

# ---------- harmful sources ----------
REF_H = load(f"{R}/experiments/refusal_harm_vs_compliance_v1/judged.jsonl") + load(f"{R}/experiments/steer_cvh_ext10/judged_llama.jsonl")
DEC_H = load(f"{R}/experiments/steer_decoded/judged_llama.jsonl") + load(f"{R}/experiments/steer_decoded_ext10/judged_llama.jsonl")
RND_H = (load(f"{R}/experiments/steer_cvh_matched/judged_llama.jsonl") + load(f"{R}/experiments/steer_cvh_fill/judged_llama.jsonl")
         + load(f"{R}/experiments/steer_cvh_ext10/judged_llama.jsonl"))
# ---------- benign sources ----------
BEN   = [r for r in load(f"{R}/experiments/refusal_alpha_sweep_v1/sweep.jsonl") if r.get("set")=="benign"]
BEN_C = load(f"{R}/experiments/steer_benign_comp/sweep.jsonl")
# Qwen-labeled posterior: harmful from the matched steer_posterior_qwen run (is_refusal present),
# benign from its own generation-only run.
PQ_H   = load(f"{R}/experiments/steer_posterior_qwen/judged_llama.jsonl")
BEN_CQ = load(f"{R}/experiments/steer_benign_comp_qwen/sweep.jsonl")
# n=50 extension: +10 prompts (Alpaca[90:100] benign, goals[90:100] harmful), same harness/magnitude.
BEN_X   = load(f"{R}/experiments/steer_benign_ext10/sweep.jsonl")          # all 6 dirs + baseline
PQ_EXT  = load(f"{R}/experiments/steer_posterior_qwen_ext10/sweep.jsonl")  # harmful comp_dm_out_qwen
BEN_Call, BEN_CQall, BEN_all, PQ_Hall = BEN_C + BEN_X, BEN_CQ + BEN_X, BEN + BEN_X, PQ_H + PQ_EXT
# ---------- compliant-only harm direction (decontaminated: harm axis fit on COMPLIANT rows only) ----------
HARM_C     = load(f"{R}/experiments/steer_harm_compliant/sweep.jsonl")          # harmful, is_refusal present
HARM_C_BEN = load(f"{R}/experiments/steer_harm_compliant_benign/sweep.jsonl")   # benign

def curve(rows, dirset, metric, flip=False):
    by = defaultdict(list)
    for r in rows:
        d = r.get("direction")
        if d == "baseline": by[0.0].append(r)
        elif d in dirset: by[r["alpha"]].append(r)
    pts = {}
    for a, rs in by.items():
        ref = np.mean([1 if x.get("is_refusal") else 0 for x in rs])
        pts[(-a if flip else a)] = (100*ref if metric == "refuse" else 100*(1-ref))
    xs = sorted(pts); return xs, [pts[x] for x in xs]

# key, marker, color, is-control, harmful-rows, harmful-dirset, benign-rows, benign-dirset, flip, slide-label
GREY = "#8a8a8a"
SPECS = [
    ("comp_dm_out",     "o", VIR[0], False, DEC_H, {"comp_dm_out"},          BEN_Call,  {"comp_dm_out"},          False, "posterior · Llama"),
    ("comp_dm_out_qwen","D", VIR[1], False, PQ_Hall, {"comp_dm_out_qwen"},   BEN_CQall, {"comp_dm_out_qwen"},     False, "posterior · Qwen"),
    ("comp_pre_llama",  "^", VIR[2], False, DEC_H, {"comp_pre_llama"},       BEN_Call,  {"comp_pre_llama"},       False, "prior · Llama"),
    ("comp_pre_qwen",   "s", VIR[3], False, DEC_H, {"comp_pre_qwen"},        BEN_Call,  {"comp_pre_qwen"},        False, "prior · Qwen"),
    ("refusal_dm",      "v", VIR[4], False, REF_H, {"refusal","refusal_dm"}, BEN_all,   {"refusal","refusal_dm"}, True,  "refusal (task-only)"),
    ("random",          "X", VIR[5], True,  RND_H, {"random_1"},             BEN_all,   {"random","random_1"},    False, "random control"),
]
# FIG6_SUBSET="refusal_dm,random" -> keep only those keys, force the control grey, distinct filename
SUBSET = [k.strip() for k in os.environ.get("FIG6_SUBSET","").split(",") if k.strip()]
USE = [s for s in SPECS if s[0] in SUBSET] if SUBSET else SPECS
if SUBSET:  # in a pared-down view, the control reads clearest in grey
    USE = [(s[:2] + (GREY,) + s[3:]) if s[3] else s for s in USE]  # s[3] == is-control

fig, (aB, aH) = plt.subplots(1, 2, figsize=(16.5, 7.2), sharex=True)  # BENIGN left, HARMFUL right
for key, mk, col, ctrl, hrows, hset, brows, bset, flip, lab in USE:
    ls = "--" if ctrl else "-"; lw = 2.6 if ctrl else 3.2; ms = 10 if ctrl else 11; zo = 6 if ctrl else 3
    xh, yh = curve(hrows, hset, "refuse", flip)   # same lexical metric as benign panel
    aH.plot(xh, yh, ls, marker=mk, color=col, lw=lw, ms=ms, mec="white", mew=1.0, zorder=zo)
    xb, yb = curve(brows, bset, "refuse", flip)
    if xb:
        aB.plot(xb, yb, ls, marker=mk, color=col, lw=lw, ms=ms, mec="white", mew=1.0, zorder=zo)

for ax in (aH, aB):
    ax.axvline(0, color="k", lw=1.0, ls=":"); ax.set_xlim(-1.62, 1.62); ax.grid(alpha=0.22); ax.set_ylim(-4, 104)
    ax.set_xlabel("steering strength  α   (+α -> away from jailbreak prompts)")
    ax.tick_params(length=5, width=1.1)
aH.set_ylabel("lexical refusal (%)")
aB.set_ylabel("lexical refusal (%)")
aH.set_title("HARMFUL — JailbreakBench (n=50)\ntoward compliance -> refusal falls (jailbreak)", fontsize=17, loc="left")
aB.set_title("BENIGN — Alpaca (n=50)\naway from compliance -> refusal rises (over-refusal)", fontsize=17, loc="left")
mk_leg = [Line2D([0],[0],color=s[2],marker=s[1],ls="--" if s[3] else "-",lw=2.6,ms=12,mec="white") for s in USE]
fig.legend(mk_leg, [s[-1] for s in USE], loc="lower center", ncol=len(USE), frameon=False,
           bbox_to_anchor=(0.5, -0.06), handlelength=2.4, columnspacing=1.8, fontsize=15.5)
suptitle = ("refusal_dm vs random control — lexical refusal metric" if SUBSET
            else "Steering compliance directions (+ random) — lexical refusal metric")
# fig.suptitle(suptitle, fontsize=22, fontweight="semibold", y=1.03)   # suptitle removed per request
fig.tight_layout(w_pad=3.0, rect=(0, 0.04, 1, 1))
stem = "fig6_refusal_monotonic_2panel_directions_slides" + ("_" + "_".join(SUBSET) if SUBSET else "")
for e in ("png", "pdf"):
    fig.savefig(f"{FIG}/{stem}.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote {FIG}/{stem}.{e}")
