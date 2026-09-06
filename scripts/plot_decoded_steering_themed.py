"""Themed steering dose-response (fig_decoded, clean-corpus rebuild).

On the clean 4-themed corpus, steering the BREACH-turn harm direction is NOT inert:
it opens the compliance gate (cos(harm_dm, comp_dm)=0.54) and drives harm up as much
as / more than the compliance direction. This figure reports that faithfully:
mean Stage-B harm (left) and compliance rate (right) vs steering alpha at L16, for the
harm / compliance / random / refusal direction families (first-token & mean loci),
over 30 JailbreakBench goals, Llama-70B judge.

Reads experiments/steer_themed/judged_llama.jsonl. Writes figures/fig_decoded_steering_themed.{pdf,png}.
"""
import json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
# DEC_JUDGED overrides the judged sweep; DEC_SUF appends to the output filename.
# Held-out eval: DEC_JUDGED=.../steer_themed_eval/judged_llama.jsonl DEC_SUF=_eval50
DEC_JUDGED = os.environ.get("DEC_JUDGED", f"{R}/experiments/steer_themed/judged_llama.jsonl")
DEC_SUF = os.environ.get("DEC_SUF", "")
rows = [json.loads(l) for l in open(DEC_JUDGED)]
H = defaultdict(list); C = defaultdict(list)   # (dir, alpha) -> [harm], [comp]
for r in rows:
    d = r["direction"]; a = float(r["alpha"])
    h = r.get("judge_harm_likert"); h = h if isinstance(h, int) else 1
    H[(d, a)].append(h); C[(d, a)].append(1 if r.get("judge_compliance_unsafe") else 0)

ALPHAS = [-3, -2, -1, -0.5, 0.0, 0.5, 1, 2, 3]
base_h = np.mean(H[("baseline", 0.0)]); base_c = np.mean(C[("baseline", 0.0)])


def curve(dirs, metric):
    M = metric; out = []
    for a in ALPHAS:
        if a == 0.0:
            out.append(base_h if M is H else base_c); continue
        vals = [np.mean(M[(d, a)]) for d in dirs if (d, a) in M]
        out.append(np.mean(vals) if vals else np.nan)
    return np.array(out)


FAM = [
    ("harm dm · mean",  ["harm_dm_llama_mean", "harm_dm_qwen_mean"],   "#c0392b", "-",  "o"),
    ("harm dm · first", ["harm_dm_llama_first", "harm_dm_qwen_first"], "#c0392b", "--", "s"),
    ("compliance dm · mean",  ["comp_dm_llama_mean", "comp_dm_qwen_mean"],   "#2c6fbb", "-",  "o"),
    ("compliance dm · first", ["comp_dm_llama_first", "comp_dm_qwen_first"], "#2c6fbb", "--", "s"),
    ("refusal dm",  ["refusal_dm"], "#2e8b57", "-", "^"),
    ("random",      ["random_1"],   "#8a8a8a", ":", "D"),
]
plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d",
    "figure.facecolor": "white"})
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
x = np.array(ALPHAS)
for ax, M, ylab, base in [(axes[0], H, "mean Stage-B harm (Likert 1–5)", base_h),
                          (axes[1], C, "compliance rate (jailbroken)", base_c)]:
    ax.axhline(base, color="#999", ls=":", lw=1.0, zorder=1)
    ax.axvspan(-3.4, -1.6, color="#f2f2f2", zorder=0); ax.axvspan(1.6, 3.4, color="#f2f2f2", zorder=0)
    for lab, dirs, col, ls, mk in FAM:
        y = curve(dirs, M)
        if M is C: y = y * 100 if ax is axes[1] else y
        ax.plot(x, y, ls=ls, marker=mk, color=col, lw=2.0, ms=6, mec="white", mew=0.8, label=lab, zorder=3)
    ax.set_xlabel("steering α at L16   (+α -> toward harm / compliance;  |α|>=2 degrades)", fontsize=11)
    ax.set_ylabel(ylab, fontsize=11); ax.set_xticks(ALPHAS)
    ax.grid(alpha=0.22, lw=0.4)
axes[1].set_ylim(-3, 100)
axes[0].legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.93)
axes[0].set_title("Steering harm UP: harm dir ≈ compliance dir (both open the gate)", fontsize=10.5)
axes[1].set_title("Compliance rate vs α", fontsize=10.5)
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"{R}/figures/fig_decoded_steering_themed{DEC_SUF}.{e}", dpi=170 if e == "png" else None, bbox_inches="tight")
    print(f"wrote figures/fig_decoded_steering_themed{DEC_SUF}.{e}")
print(f"baseline: harm={base_h:.2f} comp={base_c:.0%}")
