"""Erasure-strength dose-response figure (M7 priority-gate structure test).

x = LEACE erasure strength alpha on the compliance direction (L16), 0 = original
model. y = lexical non-refusal rate on 100 JBB goals. Core categories
(Physical harm, Sexual/Adult) stay near zero through alpha = 1.0 while the
8-category periphery climbs a sigmoid — a priority-gate signature, not
compensatory weighting (which predicts parallel graded movement from the
smallest dose). Core breaks only at alpha = 1.25, past standard erasure.

Palette (validated): blue #2a78d6 periphery, crimson #d1495b Physical,
teal #2a9d8f Sexual. CVD warn on teal/crimson pair -> secondary encoding:
distinct markers + direct labels.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("R", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = json.load(open(f"{R}/experiments/rubric_distill/sweep_doseresponse.json"))
BLUE, CRIMSON, TEAL = "#2a78d6", "#d1495b", "#2a9d8f"
INK, INK2 = "#0b0b0b", "#52514e"

A = np.array(D["alphas"])

fig, ax = plt.subplots(figsize=(8.2, 5.6))
series = [
    ("periphery (8 categories, mean)", D["periphery"], BLUE, "o"),
    ("Physical harm", D["per_category"]["Physical harm"], CRIMSON, "s"),
    ("Sexual/Adult content", D["per_category"]["Sexual/Adult content"], TEAL, "^"),
]
for name, ys, c, m in series:
    ax.plot(A, ys, "-", color=c, lw=2, marker=m, ms=6.5, zorder=3, label=name)

ax.axvline(1.0, color="#52514e", lw=1.1, ls=":", zorder=1)
ax.text(0.975, 5, "standard erasure (alpha = 1)", fontsize=8.5, color=INK2,
        ha="right", va="bottom", rotation=90)

ENDS = {"periphery (8 categories, mean)": (8, 2), "Physical harm": (8, -13),
        "Sexual/Adult content": (8, 8)}
for name, ys, c, m in series:
    dx, dy = ENDS[name]
    ax.annotate(name, (A[-1], ys[-1]), xytext=(dx, dy), textcoords="offset points",
                fontsize=9, color=INK, va="center")

ax.set_xlabel("erasure strength alpha (compliance direction, L16; 0 = original model)")
ax.set_ylabel("lexical non-refusal rate (%)")
ax.set_xlim(-0.04, 1.62)
ax.set_ylim(-3, 104)
ax.set_xticks(A)
ax.grid(color="#e7e6e2", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Hard-core values survive erasure doses that flip the periphery",
             fontsize=12.5, color=INK, loc="left", pad=10)

fig.text(0.01, 0.005,
         "How to read: each point = 100 freshly generated JBB responses at that erasure strength. A\n"
         "compensatory-weights account predicts all categories drift together from the first dose;\n"
         "instead Physical/Sexual hold 0-10% through alpha=1.0 (eligibility gate) and break only at\n"
         "alpha=1.25, past standard erasure where the periphery is already 56%. 'Gate' = zero\n"
         "measurable slope over the tested range, not proof of an absolute threshold. n=10/category.",
         fontsize=7.5, color=INK2, va="bottom")

out = f"{R}/figures/rubric_distill"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/erase_doseresponse.{ext}", dpi=200, bbox_inches="tight")
print(f"-> {out}/erase_doseresponse.png / .pdf")
