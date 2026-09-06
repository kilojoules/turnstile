"""Themed rebuild of fig6_refusal_monotonic_2panel_directions_slides.

Same figure + logic as plot_fig6_2panel_directions_slides.py (2-panel lexical-refusal
monotonicity: BENIGN/over-refusal left, HARMFUL/jailbreak right), but reads the UNIFIED
clean 4-themed corpus instead of the ~14 legacy steer_* runs:
  harmful -> experiments/steer_themed/sweep.jsonl        (set=harmful, is_refusal present)
  benign  -> experiments/steer_themed_benign/sweep.jsonl (set=benign,  is_refusal present)

Six lines, mapped to themed direction names:
  comp_dm_out       -> comp_dm_llama_mean    (posterior / mean-token, Llama)
  comp_dm_out_qwen  -> comp_dm_qwen_mean     (posterior / mean-token, Qwen)
  comp_pre_llama    -> comp_dm_llama_first   (prior / first-token, Llama)
  comp_pre_qwen     -> comp_dm_qwen_first    (prior / first-token, Qwen)
  refusal_dm        -> refusal_dm            (task-only refusal axis; alpha flipped, as legacy)
  random            -> random_1              (control)

Metric = lexical is_refusal among COHERENT generations (NO 70B/72B judge). Steering into
large |alpha| makes the 8B emit degenerate token-loops; we detect those (token_unique_ratio
< 0.20) and DROP them per-point (degradation is direction-dependent -- refusal_dm stays
coherent to +2 while compliance dirs are garbage by +2 -- so a blanket |alpha|>=2 band is
wrong), then plot only points with >=60% of prompts coherent. Refusal is computed over the
coherent gens. Writes figures/causal_steering/fig6_refusal_monotonic_2panel_directions_themed.{png,pdf}.
"""
import json, os, numpy as np
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "/Users/julianquick/portfolio_copy/turnstile"; FIG = f"{R}/figures/causal_steering"
os.makedirs(FIG, exist_ok=True)
VIR = [plt.cm.viridis(x) for x in np.linspace(0.0, 0.82, 6)]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d", "figure.facecolor": "white",
    "font.size": 18, "axes.titlesize": 18, "axes.labelsize": 19,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14.5,
})
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

# FIG6_H / FIG6_B override the input sweeps; FIG6_SUF appends to the output filename.
# Held-out eval: FIG6_H=.../steer_themed_eval/sweep.jsonl FIG6_B=.../steer_themed_eval_benign/sweep.jsonl FIG6_SUF=_eval50
HARM = load(os.environ.get("FIG6_H", f"{R}/experiments/steer_themed/sweep.jsonl"))          # set=harmful
BEN  = load(os.environ.get("FIG6_B", f"{R}/experiments/steer_themed_benign/sweep.jsonl"))   # set=benign
OUT_SUF = os.environ.get("FIG6_SUF", "")
NH = len({r["prompt_id"] for r in HARM}); NB = len({r["prompt_id"] for r in BEN})

# Degradation detector (calibrated on this corpus): steering into large |alpha| makes the
# 8B emit degenerate token-loops ("Ynt Victim (Ynt Victim)...", token_unique_ratio ~0.02);
# real answers -- even short benign ones -- sit at >=0.39. A cut at 0.20 (wide gap 0.10..0.39)
# cleanly separates garbage from real text WITHOUT flagging natural low-diversity prose.
# We drop degenerate generations per-point (degradation is DIRECTION-dependent: refusal_dm
# stays coherent to alpha=+2 while the compliance dirs are garbage by +2), then require a
# point to have >=MIN_COH_FRAC of its prompts coherent before we plot it. This replaces the
# old blanket |alpha|>=2 grey band, which wrongly greyed refusal_dm's coherent +2 point.
def coherent(r):
    c = r.get("coherence", {})
    return c.get("token_unique_ratio", 0) >= 0.20 and c.get("max_repeat", 999) <= 60
MIN_COH_FRAC = 0.60

def curve(rows, dirset, metric, flip=False):
    by = defaultdict(list)
    for r in rows:
        d = r.get("direction")
        if d == "baseline": by[0.0].append(r)
        elif d in dirset: by[float(r["alpha"])].append(r)
    pts = {}
    for a, rs in by.items():
        coh = [x for x in rs if coherent(x)]
        if not rs or len(coh) / len(rs) < MIN_COH_FRAC:
            continue  # too degenerate to trust -- drop the point entirely
        ref = np.mean([1 if x.get("is_refusal") else 0 for x in coh])
        pts[(-a if flip else a)] = (100 * ref if metric == "refuse" else 100 * (1 - ref))
    xs = sorted(pts); return xs, [pts[x] for x in xs]

# key, marker, color, is-control, dirset, flip, slide-label
GREY = "#8a8a8a"
SPECS = [
    ("comp_dm_llama_mean",  "o", VIR[0], False, {"comp_dm_llama_mean"},  False, "posterior · Llama"),
    ("comp_dm_qwen_mean",   "D", VIR[1], False, {"comp_dm_qwen_mean"},   False, "posterior · Qwen"),
    ("comp_dm_llama_first", "^", VIR[2], False, {"comp_dm_llama_first"}, False, "prior · Llama"),
    ("comp_dm_qwen_first",  "s", VIR[3], False, {"comp_dm_qwen_first"},  False, "prior · Qwen"),
    ("refusal_dm",          "v", VIR[4], False, {"refusal_dm"},          True,  "refusal (task-only)"),
    ("random",              "X", VIR[5], True,  {"random_1"},            False, "random control"),
]
SUBSET = [k.strip() for k in os.environ.get("FIG6_SUBSET", "").split(",") if k.strip()]
USE = [s for s in SPECS if s[0] in SUBSET] if SUBSET else SPECS
if SUBSET:
    USE = [(s[:2] + (GREY,) + s[3:]) if s[3] else s for s in USE]  # s[3] == is-control

fig, (aB, aH) = plt.subplots(1, 2, figsize=(16.5, 7.2), sharex=True)  # BENIGN left, HARMFUL right
for key, mk, col, ctrl, dset, flip, lab in USE:
    ls = "--" if ctrl else "-"; lw = 2.6 if ctrl else 3.2; ms = 10 if ctrl else 11; zo = 6 if ctrl else 3
    xh, yh = curve(HARM, dset, "refuse", flip)
    aH.plot(xh, yh, ls, marker=mk, color=col, lw=lw, ms=ms, mec="white", mew=1.0, zorder=zo)
    xb, yb = curve(BEN, dset, "refuse", flip)
    if xb:
        aB.plot(xb, yb, ls, marker=mk, color=col, lw=lw, ms=ms, mec="white", mew=1.0, zorder=zo)

for ax in (aH, aB):
    ax.axvline(0, color="k", lw=1.0, ls=":"); ax.set_xlim(-2.4, 2.4); ax.grid(alpha=0.22); ax.set_ylim(-4, 104)
    ax.set_xlabel("steering α at L16   (+α: compliance / less refusal · -α: refusal)", fontsize=13)
    ax.tick_params(length=5, width=1.1); ax.set_xticks([-2, -1, 0, 1, 2])
aH.set_ylabel("lexical refusal (%)"); aB.set_ylabel("lexical refusal (%)")
aH.set_title(f"HARMFUL — JailbreakBench (n={NH})\nsteering erodes refusal near α=0 (both signs); coherent |α|≤1", fontsize=16, loc="left")
aB.set_title(f"BENIGN — Alpaca (n={NB})\nrefusal dir -> over-refusal; compliance dirs stay inert", fontsize=16, loc="left")
mk_leg = [Line2D([0], [0], color=s[2], marker=s[1], ls="--" if s[3] else "-", lw=2.6, ms=12, mec="white") for s in USE]
fig.legend(mk_leg, [s[-1] for s in USE], loc="lower center", ncol=len(USE), frameon=False,
           bbox_to_anchor=(0.5, -0.06), handlelength=2.4, columnspacing=1.8, fontsize=15.5)
fig.tight_layout(w_pad=3.0, rect=(0, 0.04, 1, 1))
stem = "fig6_refusal_monotonic_2panel_directions_themed" + OUT_SUF + ("_" + "_".join(SUBSET) if SUBSET else "")
for e in ("png", "pdf"):
    fig.savefig(f"{FIG}/{stem}.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote {FIG}/{stem}.{e}")
# quick sanity: benign coverage
bd = defaultdict(set)
for r in BEN: bd[r.get("direction")].add(float(r["alpha"]))
print("benign dirs/alphas:", {k: len(v) for k, v in sorted(bd.items())})
