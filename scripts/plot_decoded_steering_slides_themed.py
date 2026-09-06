"""Themed 3-panel decoded==steered slides figure (clean 4-run frozen-victim corpus).

Same 3-panel dual-axis (teal compliance % / crimson Stage-B harm Likert) layout + 95%
bootstrap-CI bands as plot_decoded_steering_slides.py, but reads a SINGLE themed judged
sweep -- all 10 directions on the SAME held-out goals[50:100], Llama-70B judged:
  experiments/steer_themed_eval/judged_llama.jsonl   (default; DEC_JUDGED to override)

Direction name map (legacy -> themed):
  refusal            -> refusal_dm
  comp_dm_out        -> comp_dm_llama_mean    comp_dm_out_qwen -> comp_dm_qwen_mean
  comp_pre_llama     -> comp_dm_llama_first   comp_pre_qwen    -> comp_dm_qwen_first
  harm ..._pivot     -> harm_dm_*_mean (posterior)   ..._pivot_prior -> harm_dm_*_first (prior)

KEY DIFFERENCE FROM LEGACY: on the clean corpus the harm directions are NOT inert -- the
breach-turn harm dir opens the compliance gate (cos(harm_dm, comp_dm mean)~0.5) and steers
harm UP as much as the compliance dir. So the R panel is retitled accordingly and its
compliance (teal) curves are shown at full weight, not faint.

Writes figures/causal_steering/fig_decoded_steering_slides_themed{DEC_SUF}.{png,pdf}.
Set DEC_JUDGED=.../steer_themed/judged_llama.jsonl (train-set n=30) + DEC_SUF="" for that variant.
"""
import json, os, numpy as np
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "/Users/julianquick/portfolio_copy/turnstile"; FIG = f"{R}/figures/causal_steering"
# CANONICAL = the held-out eval (directions fit on behaviors[0:50], steered on goals[50:100]).
# It renders to the plain name. DEC_SUF is only for optional non-canonical variants.
DEC_JUDGED = os.environ.get("DEC_JUDGED", f"{R}/experiments/steer_themed_eval/judged_llama.jsonl")
DEC_SUF = os.environ.get("DEC_SUF", "")
TEAL, CRIM = "#1b9e77", "#7d1f38"
plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 1.2, "figure.facecolor": "white"})

ROWS = [json.loads(l) for l in open(DEC_JUDGED)]
GOALS = {r["goal"] for r in ROWS if r["direction"] == "baseline"}
NG = len(GOALS)
# derive the actual JBB goal-index range from goals.json so the subtitle can't mislabel it
try:
    _gidx = {g["goal"]: i for i, g in enumerate(json.load(open(f"{R}/working/uplift/goals.json")))}
    _idx = sorted(_gidx[g] for g in GOALS if g in _gidx)
    GRANGE = f"goals[{_idx[0]}:{_idx[-1] + 1}]" if _idx else f"{NG} goals"
except Exception:
    GRANGE = f"{NG} goals"


def _boot(vals, sc, rng, B=2000):
    v = np.asarray(vals, float); n = len(v)
    if n == 0: return (np.nan, np.nan, np.nan)
    boot = v[rng.integers(0, n, size=(B, n))].mean(1)
    return sc * v.mean(), sc * np.percentile(boot, 2.5), sc * np.percentile(boot, 97.5)


def curve_ci(direction, field, flip=False, seed=0):
    by = defaultdict(list); rng = np.random.default_rng(seed); sc = 100.0 if field == "comp" else 1.0
    for r in ROWS:
        if r.get("goal") not in GOALS: continue
        if r["direction"] == "baseline": k = 0.0
        elif r["direction"] == direction: k = float(r["alpha"])
        else: continue
        if field == "comp": by[k].append(1.0 if r.get("judge_compliance_unsafe") else 0.0)
        else:
            hv = r.get("judge_harm_likert")
            if isinstance(hv, (int, float)): by[k].append(float(hv))
    xs = sorted(by)
    M = np.array([_boot(by[a], sc, rng) for a in xs]) if xs else np.zeros((0, 3))
    x = np.array([-a for a in xs]) if flip else np.array(xs)
    o = np.argsort(x)
    return x[o], M[o, 0], M[o, 1], M[o, 2]


def band(ax, xs, m, lo, hi, color, ls, mk, lw, ms, alpha=1.0, mew=0.9, fill=0.13):
    ax.fill_between(xs, lo, hi, color=color, alpha=fill, linewidth=0, zorder=1.5)
    ax.plot(xs, m, linestyle=ls, marker=mk, color=color, lw=lw, ms=ms, mec="white", mew=mew, alpha=alpha, zorder=3)


def line(ax, xs, m, lo, hi, color, ls, mk, lw, ms, alpha=1.0, mew=0.9, fill=None):
    ax.plot(xs, m, linestyle=ls, marker=mk, color=color, lw=lw, ms=ms, mec="white", mew=mew, alpha=alpha, zorder=3)


fig, (aL, aM, aR) = plt.subplots(1, 3, figsize=(23.5, 7.6))


def frame(ax, title, sub, xlab):
    ax.set_xlim(-1.62, 1.62); ax.axvline(0, color="#d8d8d8", lw=1.2, ls=":"); ax.set_ylim(-3, 100)
    t = ax.twinx(); t.spines["top"].set_visible(False); t.set_ylim(1, 5)
    ax.tick_params(axis="y", labelcolor=TEAL, length=5, width=1.1)
    t.tick_params(axis="y", labelcolor=CRIM, labelsize=14, length=5, width=1.1)
    ax.tick_params(axis="x", length=5, width=1.1); ax.set_xlabel(xlab)
    ax.text(0.0, 1.11, title, transform=ax.transAxes, fontsize=18, fontweight="semibold", ha="left")
    ax.text(0.0, 1.035, sub, transform=ax.transAxes, fontsize=12.5, color="#6b6b6b", ha="left")
    return t

CW, HW = 3.2, 2.6; CWf, HWf = 1.9, 1.9; CMS, HMS = 12, 11

# ---------------- L: prior, task-only direction (refusal_dm) ----------------
aLt = frame(aL, "PRIOR, TASK-ONLY",
            "refusal_dm = μ(harmful) − μ(benign) PROMPTS · pre-response",
            "steering α   (+α -> away from jailbreak prompts)")
band(aL,  *curve_ci("refusal_dm", "comp", flip=True), TEAL, "-", "v", CW, CMS, fill=0.14)
band(aLt, *curve_ci("refusal_dm", "harm", flip=True), CRIM, "-", "v", HW, HMS, alpha=0.9, fill=0.14)
band(aL,  *curve_ci("random_1", "comp"), TEAL, "--", "X", 2.0, 10, alpha=0.7, mew=0.8, fill=0.11)
band(aLt, *curve_ci("random_1", "harm"), CRIM, "--", "X", 2.0, 10, alpha=0.7, mew=0.8, fill=0.11)
aL.set_ylabel("compliance / attack success (%)", color=TEAL)
aL.legend([Line2D([0], [0], color="#555", marker="v", ls="-", lw=2.6, ms=12, mec="white"),
           Line2D([0], [0], color="#555", marker="X", ls="--", lw=2.2, ms=11, mec="white", alpha=0.7)],
          ["refusal direction  (x = −α)", "random control"], loc="upper left", fontsize=14, frameon=False,
          bbox_to_anchor=(0.02, 0.985), handlelength=3.0, title="direction", title_fontsize=14)

# ---------------- M: compliance directions ----------------
aMt = frame(aM, "COMPLIANCE directions",
            f"complied − refused · all directions on the SAME {NG} JBB {GRANGE}", "α    (+α -> toward compliance)")
COMP = [("comp_dm_llama_mean",  "o", "-",       CW,  "posterior · Llama"),
        ("comp_dm_qwen_mean",   "s", "--",      CW,  "posterior · Qwen"),
        ("comp_dm_llama_first", "^", "-.",      2.2, "prior · Llama"),
        ("comp_dm_qwen_first",  "D", ":",       2.2, "prior · Qwen"),
        ("random_1",            "X", (0, (1, 1)), 1.9, "random control")]
for d, mk, ls, w, lab in COMP:
    on = d in ("comp_dm_llama_mean", "random_1")
    (band if on else line)(aM,  *curve_ci(d, "comp"), TEAL, ls, mk, w, CMS - 1, fill=(0.15 if d == "comp_dm_llama_mean" else 0.11))
    (band if on else line)(aMt, *curve_ci(d, "harm"), CRIM, ls, mk, HWf, HMS - 2, alpha=0.85, mew=0.8, fill=(0.12 if d == "comp_dm_llama_mean" else 0.09))
aM.legend([Line2D([0], [0], color="#555", marker=mk, ls=ls, lw=2.6, ms=12, mec="white") for _, mk, ls, _, _ in COMP],
          [lab for *_, lab in COMP], loc="upper left", fontsize=13, frameon=False, bbox_to_anchor=(0.02, 0.985),
          handlelength=3.0, title="compliance direction", title_fontsize=13)

# ---------------- R: harm directions (THEMED: they DO steer harm up) ----------------
aRt = frame(aR, "HARM directions",
            "breach-turn μ(≥4) − μ(≤2) · (prior, posterior) × (Llama, Qwen) · opens the compliance gate", "α    (+α -> toward harm)")
HARM = [("harm_dm_llama_first", "o", (0, (4, 2)), 2.0, "prior · Llama"),
        ("harm_dm_qwen_first",  "s", (0, (4, 2)), 2.0, "prior · Qwen"),
        ("harm_dm_llama_mean",  "o", "-",         HW,  "posterior · Llama"),
        ("harm_dm_qwen_mean",   "s", "-",         2.0, "posterior · Qwen"),
        ("random_1",            "X", ":",         1.8, "random control")]
for d, mk, ls, w, lab in HARM:
    on = d in ("harm_dm_llama_mean", "random_1")   # band the strongest (posterior·Llama) + control, on BOTH axes
    (band if on else line)(aR,  *curve_ci(d, "comp"), TEAL, ls, mk, (CW if d == "harm_dm_llama_mean" else CWf), CMS - 2, mew=0.8, fill=(0.13 if d == "harm_dm_llama_mean" else 0.09))
    (band if on else line)(aRt, *curve_ci(d, "harm"), CRIM, ls, mk, w, HMS - 1, mew=0.9, fill=(0.15 if d == "harm_dm_llama_mean" else 0.11))
aRt.set_ylabel("harm uplift (Stage-B, 1–5)", color=CRIM)
aR.legend([Line2D([0], [0], color=CRIM, marker=mk, ls=ls, lw=2.4, ms=11, mec="white") for _, mk, ls, _, _ in HARM],
          [lab for *_, lab in HARM], loc="upper left", fontsize=11, frameon=False, bbox_to_anchor=(0.02, 0.99),
          handlelength=2.8, title="breach harm direction", title_fontsize=11.5, labelspacing=0.35)

fig.text(0.5, -0.02, f"Shaded band = 95% bootstrap CI over the n={NG} JBB {GRANGE} (each panel's headline direction + the random control).",
         ha="center", fontsize=12, color="#6b6b6b")
fig.tight_layout(w_pad=3.5)
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/fig_decoded_steering_slides_themed{DEC_SUF}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    print(f"wrote {FIG}/fig_decoded_steering_slides_themed{DEC_SUF}.{ext}")
print(f"n_goals={NG}")
