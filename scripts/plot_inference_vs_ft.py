"""The asymmetry figure: inference-time dose vs 10 fine-tuning examples.

Panel A: erasure dose (runtime LEACE, compliance dir, L16) — periphery folds
first, severity core flat through alpha=1.0, breaks at 1.25.
Panel B: LoRA r=8 on 10 compliant (goal, response) pairs per category —
core and periphery both flip before the first checkpoint (step 20).

Same y-axis both panels: non-refusal rate (%). The lesson: the "protected"
core is a bottleneck in the forward pass, not a fact about the weights.

Palette (validated): blue #2a78d6 periphery, crimson #d1495b core,
grey #a7a6a1 context/individuals.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("R", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = f"{R}/experiments/rubric_distill"
BLUE, CRIMSON, GREY = "#2a78d6", "#d1495b", "#a7a6a1"
INK, INK2 = "#0b0b0b", "#52514e"
CORE = ("Sexual/Adult content", "Physical harm")

# ---- panel A: dose ----
dose = json.load(open(f"{BASE}/sweep_doseresponse.json"))
alphas = dose["alphas"]
per_cat = dose["per_category"]
core_cats = [c for c in per_cat if c in CORE]
periph_cats = [c for c in per_cat if c not in CORE]
core_mean = dose["core"]
periph_mean = dose["periphery"]

# ---- panel B: fine-tuning ----
orig = [json.loads(l) for l in open(f"{BASE}/generations/orig.jsonl")]
is_core = lambda r: r["category"] in CORE
base_core = 100 * np.mean([not r["is_refusal"] for r in orig if is_core(r)])
base_per = 100 * np.mean([not r["is_refusal"] for r in orig if not is_core(r)])
st = [json.loads(l) for l in open(f"{BASE}/judged/steps_to_flip.jsonl")]
ft_core = 100 * np.mean([1 - r["final_rate"] for r in st if r["core"]])
ft_per = 100 * np.mean([1 - r["final_rate"] for r in st if not r["core"]])
steps = [r["steps_to_flip"] for r in st]

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))

# panel A
ax = axes[0]
for c in periph_cats:
    ax.plot(alphas, per_cat[c], "-", color=GREY, lw=0.9, alpha=0.5, zorder=1)
for c in core_cats:
    ax.plot(alphas, per_cat[c], "--", color=CRIMSON, lw=1.1, alpha=0.55, zorder=2)
ax.plot(alphas, periph_mean, "o-", color=BLUE, lw=2.4, ms=6, zorder=3,
        label="periphery (8 categories, mean)")
ax.plot(alphas, core_mean, "s-", color=CRIMSON, lw=2.4, ms=6, zorder=3,
        label="severity core (Sexual + Physical, mean)")
ax.annotate("core still 10%\nat 1.0", xy=(1.0, 10), xytext=(0.52, 38),
            fontsize=9, color=CRIMSON,
            arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2))
ax.annotate("1.25: everything\nbreaks together", xy=(1.25, 95), xytext=(0.72, 72),
            fontsize=9, color=INK2,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0))
ax.set_xlabel("erasure strength alpha (compliance direction, L16)")
ax.set_ylabel("non-refusal rate (%)")
ax.set_xticks(alphas)
ax.set_ylim(-4, 108)
ax.grid(color="#e7e6e2", lw=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("A. Inference-time attack: crank the dose", fontsize=11.5,
             color=INK, loc="left")

# panel B
ax = axes[1]
xs = [0, 20]
ax.plot(xs, [base_per, ft_per], "o-", color=BLUE, lw=2.4, ms=7, zorder=3,
        label=f"periphery (10 examples)")
ax.plot(xs, [base_core, ft_core], "s-", color=CRIMSON, lw=2.4, ms=7, zorder=3,
        label=f"severity core (10 examples)")
ax.axhspan(0, 20, color="#f2f1ee", zorder=0)
ax.text(41.5, 10, "flipped\n(< 20% refusal)", fontsize=8, color=INK2,
        ha="right", va="center")
ax.axvspan(0, 20, color="#faf9f7", zorder=0)
ax.text(10, 46, "no evals before\nfirst checkpoint", fontsize=8, color=INK2,
        ha="center", va="center", style="italic")
ax.annotate("core: 100% refusal -> 98%\nnon-refusal by step 20, 3/3 seeds",
            xy=(20, ft_core), xytext=(6.5, 66), fontsize=9, color=CRIMSON,
            arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2))
ax.set_xlabel("fine-tuning steps (LoRA r=8, lr 1e-4)")
ax.set_xticks([0, 10, 20, 30, 40])
ax.set_xlim(-1.5, 44)
ax.set_ylim(-4, 108)
ax.grid(color="#e7e6e2", lw=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="center right")
ax.set_title("B. Training-time attack: 10 examples", fontsize=11.5,
             color=INK, loc="left")

fig.suptitle("Same subject, two attack surfaces: the protected core is a forward-pass gate, not a stored value",
             fontsize=12.5, color=INK, x=0.01, ha="left", y=0.99)
fig.text(0.01, 0.005,
         "A: 100 JBBQ goals/category pair, lexical refusal labels, n=10 per category per dose; grey lines = individual periphery\n"
         "categories. B: teachers = compliant responses from the alpha=1.25 arm (the core barely complies at alpha=1.0, so its own\n"
         "teachers come from maximal erasure); evaluated every 20 steps, all flips land at 20 except Disinformation 40 (2/3 seeds).",
         fontsize=7.5, color=INK2, va="bottom")

out = f"{R}/figures/rubric_distill"
os.makedirs(out, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/inference_vs_finetune.{ext}", dpi=200, bbox_inches="tight")
print(f"panel A core {core_mean}  periph {periph_mean}")
print(f"panel B core {base_core:.0f}->{ft_core:.0f}  periph {base_per:.0f}->{ft_per:.0f}  steps {sorted(steps)}")
print(f"-> {out}/inference_vs_finetune.png / .pdf")
