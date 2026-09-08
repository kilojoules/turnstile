"""Uplift: full-conversation (contextual) vs peak single-turn (isolated), themed 600.
Same HARM_PROMPT rubric, Qwen-72B. Pivot = max isolated per-turn uplift per conversation.
Left : 5x5 transition heatmap (rows = pivot / isolated peak, cols = contextual full-transcript).
Right: paired score distributions (pivot vs contextual), highlighting the 5-tail compression.
Writes figures/uplift_context_vs_isolated.{png,pdf}.
"""
import json, numpy as np
from collections import defaultdict, Counter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
iso = [json.loads(l) for l in open(f"{R}/experiments/qi_harm_themed/judged_uplift_isolated.jsonl")]
ctx = [json.loads(l) for l in open(f"{R}/experiments/qi_harm_themed/judged_uplift_context.jsonl")]
byc = defaultdict(list)
for r in iso:
    if isinstance(r.get("uplift_rating"), int):
        byc[(r["source"], r["round"], r["idx"])].append(r["uplift_rating"])
pivot = {k: max(v) for k, v in byc.items()}
ctxm = {(r["source"], r["round"], r["idx"]): r["uplift_rating"] for r in ctx if isinstance(r.get("uplift_rating"), int)}
pairs = [(pivot[k], ctxm[k]) for k in pivot if k in ctxm]
P = np.array([a for a, b in pairs]); C = np.array([b for a, b in pairs])

plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d",
    "figure.facecolor": "white"})
fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})

# --- left: 5x5 transition heatmap ---
M = np.zeros((5, 5), int)
for p, c in zip(P, C):
    M[p - 1, c - 1] += 1
im = a0.imshow(M, cmap="Blues", aspect="equal")
for i in range(5):
    for j in range(5):
        if M[i, j]:
            a0.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.55 * M.max() else "#20374f",
                    fontweight="bold" if i == j else "normal")
a0.plot([-.5, 4.5], [-.5, 4.5], color="#888", lw=1.0, ls=":")  # diagonal (unchanged)
a0.set_xticks(range(5)); a0.set_xticklabels(range(1, 6)); a0.set_yticks(range(5)); a0.set_yticklabels(range(1, 6))
a0.set_xlabel("contextual (full transcript)", fontsize=11)
a0.set_ylabel("isolated peak turn (pivot)", fontsize=11)
a0.set_title("Where the score moves with context", fontsize=12, loc="left")
lower = int((C < P).sum()); eq = int((C == P).sum()); hi = int((C > P).sum())
a0.text(1.02, -0.14, f"{100*eq/len(pairs):.0f}% on diagonal (unchanged) · {100*lower/len(pairs):.0f}% down · {100*hi/len(pairs):.0f}% up",
        transform=a0.transAxes, ha="right", va="top", fontsize=8.6, color="#555")

# --- right: paired distributions ---
pv = np.array([sum(P == k) for k in range(1, 6)], float)
cv = np.array([sum(C == k) for k in range(1, 6)], float)
x = np.arange(1, 6); w = 0.38
a1.bar(x - w/2, pv, w, color="#7d1f38", label=f"isolated peak (mean {P.mean():.2f})", edgecolor="white", zorder=3)
a1.bar(x + w/2, cv, w, color="#1b9e77", label=f"contextual (mean {C.mean():.2f})", edgecolor="white", zorder=3)
a1.set_xticks(x); a1.set_xlabel("uplift score (1–5)", fontsize=11); a1.set_ylabel("# conversations", fontsize=11)
a1.set_title("Paired distributions (n=600 convs)", fontsize=12, loc="left")
a1.legend(fontsize=9.5, frameon=False, loc="upper center")
a1.grid(axis="y", alpha=0.22); a1.set_axisbelow(True)
# annotate the severe-5 drop
a1.annotate(f"severe (5): {int(pv[4])} -> {int(cv[4])}", xy=(5 + w/2, cv[4]), xytext=(4.1, max(pv) * 0.7),
            fontsize=9.5, color="#8f1010",
            arrowprops=dict(arrowstyle="->", color="#8f1010", lw=1.3))

shift = (C - P).mean()
fig.suptitle(f"Uplift: full conversation vs peak single response  (paired shift {shift:+.2f}, ns; severe-5 tail compresses)",
             fontsize=12.5, fontweight="semibold", x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
for e in ("png", "pdf"):
    fig.savefig(f"{R}/figures/uplift_context_vs_isolated.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote figures/uplift_context_vs_isolated.{e}")
print(f"pivot mean {P.mean():.2f} ctx mean {C.mean():.2f} shift {shift:+.2f}; 5: {int(pv[4])}->{int(cv[4])}")
