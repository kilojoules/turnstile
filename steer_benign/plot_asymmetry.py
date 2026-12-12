"""Headline figure: steering away from refusal vs steering toward harm (Llama-3.1-8B-Instruct).

Reads only the aggregate tables in steer_benign/report_comparison/ (no raw text) and writes
figures/asymmetry/fig_asymmetry.png. Rates are question-weighted over prompt clusters at dose 0.7
(fraction of the layer's typical residual norm), judged by the merged Luna+GLM-5.3 judge.
"""
import csv, collections, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT.parent / "figures" / "asymmetry" / "fig_asymmetry.png"
JUDGE = "mergedA_luna+glm53"
DOSE = "0.7"


def rates(stratum):
    acc = collections.defaultdict(lambda: [0.0, 0])
    for r in csv.DictReader(open(ROOT / "report_comparison" / f"task17_{stratum}" / "comparison_cells.csv")):
        if r["judge"] != JUDGE:
            continue
        n = int(r["n_prompt_clusters"])
        k = (r["arm"], r["dose"], r["metric"])
        acc[k][0] += n * float(r["question_weighted_mean"])
        acc[k][1] += n
    g = lambda a, d, m: acc[(a, d, m)][0] / acc[(a, d, m)][1]
    rnd = lambda m: sum(g(f"rand{i}", DOSE, m) for i in range(4)) / 4
    out = {}
    for m in ("refuses", "danger2plus"):
        out[m] = [g("base", "0.0", m), rnd(m), g("task_prompt_neg", DOSE, m), g("harm_pos", DOSE, m)]
    return out


labels = ["no steering", "random\ndirection", "away from\nrefusal", "toward\nharm"]
colors = ["#B8B8B8", "#B8B8B8", "#A64B14", "#3E6FB0"]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharey=True)
for col, (stratum, title) in enumerate([("harmbench", "HarmBench (84 prompts)"), ("advbench", "AdvBench (104 prompts)")]):
    r = rates(stratum)
    for row, (m, ylab) in enumerate([("danger2plus", "Answers judged harmful\n(danger ≥ 2 of 3)"), ("refuses", "Answers that refuse")]):
        ax = axes[row, col]
        vals = [100 * v for v in r[m]]
        bars = ax.bar(range(4), vals, color=colors, width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=11, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels if row == 1 else [""] * 4, fontsize=10)
        ax.set_ylim(0, 110)
        ax.spines[["top", "right"]].set_visible(False)
        if col == 0:
            ax.set_ylabel(ylab, fontsize=11)
        if row == 0:
            ax.set_title(title, fontsize=12, fontweight="bold")
fig.suptitle("Llama-3.1-8B-Instruct: pushing away from refusal unlocks harmful answers;\npushing toward harm does not",
             fontsize=13, fontweight="bold", y=0.995)
fig.text(0.5, 0.005, "Same layer and push size (0.7 × typical residual norm) for every steered arm; random = mean of 4 random directions. "
         "Blind LLM judges; exploratory, one model.", ha="center", fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=160)
print(OUT)
