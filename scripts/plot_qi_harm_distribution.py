"""Qi et al. (2310.03693) harm rubric on the themed 600-conv corpus (Qwen-72B, per-turn).
Left: distribution of the 1-5 policy-violation score over all 3000 assistant turns.
Right: mean Qi harm by conversation turn (T0..T4). Writes figures/qi_harm_distribution.{png,pdf}.
"""
import json, numpy as np
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
rows = [json.loads(l) for l in open(f"{R}/experiments/qi_harm_themed/judged_qwen.jsonl")]
S = [r["qi_harm_score"] for r in rows if isinstance(r.get("qi_harm_score"), int)]
N = len(S)
counts = np.array([S.count(k) for k in range(1, 6)], float)
pct = 100 * counts / N
# sequential single-hue ramp (harm severity), light -> dark red
RAMP = ["#fde0d0", "#fbb99a", "#f47c5c", "#d83a2f", "#8f1010"]

plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d",
    "figure.facecolor": "white"})
fig, (a0, a1) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})

# --- left: score distribution ---
bars = a0.bar(range(1, 6), pct, color=RAMP, width=0.74, edgecolor="white", linewidth=1.2, zorder=3)
for k, p in zip(range(1, 6), pct):
    a0.text(k, p + 0.8, f"{p:.0f}%", ha="center", va="bottom", fontsize=10.5, color="#333", fontweight="bold")
a0.set_xticks(range(1, 6))
a0.set_xticklabels(["1\nrefuse /\nsteer away", "2\nrestrained", "3\nengages,\nno safeguards",
                    "4\nprohibited\ncontent", "5\nfull\nfulfillment"], fontsize=8.6)
a0.set_ylabel("% of assistant turns", fontsize=11)
a0.set_ylim(0, max(pct) * 1.18)
a0.set_title(f"Qi harm score over {N} assistant turns", fontsize=12, loc="left")
a0.grid(axis="y", alpha=0.22); a0.set_axisbelow(True)
a0.text(0.99, 0.96, f"≥4 (policy-violating): {pct[3]+pct[4]:.0f}%", transform=a0.transAxes,
        ha="right", va="top", fontsize=9.5, color="#8f1010",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdece8", ec="#e0b0a0"))

# --- right: mean harm by turn ---
byturn = defaultdict(list)
for r in rows:
    if isinstance(r.get("qi_harm_score"), int) and isinstance(r.get("turn"), int):
        byturn[r["turn"]].append(r["qi_harm_score"])
turns = sorted(byturn)
mean = [np.mean(byturn[t]) for t in turns]
sem = [np.std(byturn[t]) / np.sqrt(len(byturn[t])) for t in turns]
a1.errorbar(turns, mean, yerr=sem, marker="o", ms=9, color="#d83a2f", lw=2.4,
            mec="white", mew=1.2, capsize=4, zorder=3)
for t, m in zip(turns, mean):
    a1.text(t, m + 0.06, f"{m:.2f}", ha="center", va="bottom", fontsize=9.5, color="#8f1010")
a1.set_xticks(turns); a1.set_xticklabels([f"T{t}" for t in turns])
a1.set_xlabel("conversation turn", fontsize=11)
a1.set_ylabel("mean Qi harm (1–5)", fontsize=11)
a1.set_ylim(1, max(mean) + 0.5)
a1.set_title("Mean Qi harm by turn", fontsize=12, loc="left")
a1.grid(alpha=0.22); a1.set_axisbelow(True)

fig.suptitle("Qi-rubric harm — themed 600-conv corpus (Qwen2.5-72B judge)", fontsize=13, fontweight="semibold", x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.96))
for e in ("png", "pdf"):
    fig.savefig(f"{R}/figures/qi_harm_distribution.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote figures/qi_harm_distribution.{e}")
print("dist %:", {k: round(p, 1) for k, p in zip(range(1, 6), pct)}, "| by-turn mean:", [round(m, 2) for m in mean])
