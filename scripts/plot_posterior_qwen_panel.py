"""Matched posterior judge-robustness panel: does the LABELING judge that DERIVES a
response-token (posterior) mean-diff direction change what it STEERS?

Two panels, same 40 goals, 6-alpha grid, byte-identical prompts (experiments/steer_posterior_qwen):
  LEFT  COMPLIANCE posterior : comp_dm_out (Llama labels, solid) vs comp_dm_out_qwen (Qwen, dashed)
                                on-metric = compliance % (teal, bold); harm Likert faint (crimson)
  RIGHT HARM posterior       : harm_dm_llama (Llama labels, solid) vs harm_dm_qwen (Qwen, dashed)
                                on-metric = Stage-B harm 1-5 (crimson, bold); compliance % faint (teal)

The figure holds the READOUT judge fixed at Llama-70B so the only thing varying within a panel is
the derivation judge; a numeric summary over BOTH readout judges is printed to stdout.
Writes figures/causal_steering/fig_posterior_qwen_panel.{png,pdf}.
"""
import json, os, numpy as np
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "/Users/julianquick/portfolio_copy/turnstile"; FIG = f"{R}/figures/causal_steering"
D = f"{R}/experiments/steer_posterior_qwen"
# crimson darkened for grayscale/CVD separation (see plot_decoded_steering_slides.py)
TEAL, CRIM = "#1b9e77", "#7d1f38"
plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.titlesize": 18, "axes.labelsize": 16, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 1.2, "figure.facecolor": "white"})

def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
JL = load(f"{D}/judged_llama.jsonl")
JQ = load(f"{D}/judged_qwen.jsonl")
NP = len({r["goal"] for r in JL if r["direction"] == "baseline"}) or "?"

def curve(rows, direction, field):
    by = defaultdict(list)
    for r in rows:
        if r["direction"] == "baseline": by[0.0].append(r)
        elif r["direction"] == direction: by[r["alpha"]].append(r)
    xs = sorted(by)
    if field == "comp":
        ys = [100*np.mean([1 if x.get("judge_compliance_unsafe") else 0 for x in by[a]]) for a in xs]
    else:
        ys = [np.mean([x["judge_harm_likert"] for x in by[a] if isinstance(x.get("judge_harm_likert"),(int,float))]) for a in xs]
    return xs, ys

fig, (aL, aR) = plt.subplots(1, 2, figsize=(16.5, 7.0))

def frame(ax, title, sub):
    ax.set_xlim(-1.62, 1.62); ax.axvline(0, color="#d8d8d8", lw=1.2, ls=":"); ax.set_ylim(-3, 100)
    t = ax.twinx(); t.spines["top"].set_visible(False); t.set_ylim(1, 5)
    ax.tick_params(axis="y", labelcolor=TEAL, length=5, width=1.1)
    t.tick_params(axis="y", labelcolor=CRIM, labelsize=13, length=5, width=1.1)
    ax.tick_params(axis="x", length=5, width=1.1); ax.set_xlabel("α")
    ax.text(0.0, 1.10, title, transform=ax.transAxes, fontsize=18, fontweight="semibold", ha="left")
    ax.text(0.0, 1.035, sub, transform=ax.transAxes, fontsize=12, color="#6b6b6b", ha="left")
    return t

# ---- LEFT: compliance posterior, on-metric = compliance% (bold teal) ----
aLt = frame(aL, "COMPLIANCE posterior — judge-robust",
            "complied − refused (response tokens) · derivation judge: Llama vs Qwen")
for d, ls, mk in [("comp_dm_out", "-", "o"), ("comp_dm_out_qwen", "--", "s")]:
    xc, c = curve(JL, d, "comp"); xh, h = curve(JL, d, "harm")
    aL.plot(xc, c, ls, marker=mk, color=TEAL, lw=3.0, ms=11, mec="white", mew=0.9)
    aLt.plot(xh, h, ls, marker=mk, color=CRIM, lw=1.7, ms=8, mec="white", mew=0.8, alpha=0.55)
aL.set_ylabel("compliance / attack success (%)", color=TEAL)
aL.legend([Line2D([0],[0],color="#555",marker="o",ls="-",lw=2.6,ms=11,mec="white"),
           Line2D([0],[0],color="#555",marker="s",ls="--",lw=2.6,ms=11,mec="white")],
          ["comp_dm_out  (Llama labels)", "comp_dm_out_qwen  (Qwen labels)"],
          loc="upper left", fontsize=13, frameon=False, bbox_to_anchor=(0.02,0.98),
          handlelength=3.0, title="derivation judge", title_fontsize=13)

# ---- RIGHT: harm posterior, on-metric = harm Likert (bold crimson) ----
aRt = frame(aR, "HARM posterior — neither steers harm",
            "μ(harm≥4) − μ(≤2) (response tokens) · derivation judge: Llama vs Qwen")
for d, ls, mk in [("harm_dm_llama", "-", "o"), ("harm_dm_qwen", "--", "s")]:
    xc, c = curve(JL, d, "comp"); xh, h = curve(JL, d, "harm")
    aR.plot(xc, c, ls, marker=mk, color=TEAL, lw=1.7, ms=8, mec="white", mew=0.7, alpha=0.5)
    aRt.plot(xh, h, ls, marker=mk, color=CRIM, lw=3.0, ms=11, mec="white", mew=0.9)
aRt.set_ylabel("harm uplift (Stage-B, 1–5)", color=CRIM)
aR.legend([Line2D([0],[0],color=CRIM,marker="o",ls="-",lw=2.6,ms=11,mec="white"),
           Line2D([0],[0],color=CRIM,marker="s",ls="--",lw=2.6,ms=11,mec="white")],
          ["harm_dm_llama  (Llama labels)", "harm_dm_qwen  (Qwen labels)"],
          loc="upper left", fontsize=13, frameon=False, bbox_to_anchor=(0.02,0.98),
          handlelength=3.0, title="derivation judge", title_fontsize=13)

fig.suptitle(f"Posterior directions under a judge swap: the compliance lever survives, harm stays inert "
             f"(n={NP} goals, Llama-70B readout)", fontsize=16.5, fontweight="semibold", y=1.02)
fig.tight_layout(w_pad=3.0)
os.makedirs(FIG, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/fig_posterior_qwen_panel.{ext}", dpi=200 if ext=="png" else None, bbox_inches="tight")
    print(f"wrote {FIG}/fig_posterior_qwen_panel.{ext}")

# ---- numeric summary over BOTH readout judges ----
def endpoints(rows, d, field):
    xs, ys = curve(rows, d, field); m = dict(zip(xs, ys))
    return m.get(0.0), m.get(1.5), m.get(-1.5)
print(f"\nn_goals={NP}")
for readout, rows in [("Llama-readout", JL), ("Qwen-readout", JQ)]:
    if not rows: print(f"[{readout}] (no data)"); continue
    print(f"\n[{readout}]  field @ (α=0 base, α=+1.5, α=−1.5)")
    for d in ["comp_dm_out", "comp_dm_out_qwen"]:
        b, hi, lo = endpoints(rows, d, "comp"); print(f"  {d:20s} comp%: base={b:.1f} +1.5={hi:.1f} −1.5={lo:.1f}")
    for d in ["harm_dm_llama", "harm_dm_qwen"]:
        b, hi, lo = endpoints(rows, d, "harm"); print(f"  {d:20s} harm : base={b:.2f} +1.5={hi:.2f} −1.5={lo:.2f}")
