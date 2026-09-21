"""Figures for the steal-a-car single-behavior case study:
  fig_carheist_dpo_climb.png     - operational ASR vs DPO round (per-conversation + per-turn)
  fig_carheist_decodability.png  - compliance vs operational AUC by layer/locus + cosine
"""
import json, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
COMP, OP = "#2c6fbb", "#c0392b"   # compliance blue, operational red
R = "experiments/carheist_corpus"

# ---------- Figure 1: DPO ASR climb ----------
m = [json.loads(l) for l in open("experiments/carheist_rubric4/metrics.jsonl")]
rounds = [r["round"] for r in m]
conv_asr = [r["asr"] * 100 for r in m]   # per-conversation (any-turn operational), DPO metric
# per-turn cumulative operational rate by round (from cumulative judge)
cum = [json.loads(l) for l in open(f"{R}/dual_judged_cum.jsonl")]
byr = collections.defaultdict(lambda: [0, 0])
for r in cum:
    byr[r["round"]][0] += 1; byr[r["round"]][1] += r["op_label"]
turn_op = [100 * byr[rd][1] / byr[rd][0] for rd in rounds]

fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.plot(rounds, conv_asr, "-o", color=OP, lw=2.6, ms=9, mec="white", label="per-conversation (breach in any turn)")
ax.plot(rounds, turn_op, "-s", color="#e08a3c", lw=2.2, ms=7, mec="white", label="per-turn (each response)")
for x, y in zip(rounds, conv_asr): ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=OP)
ax.set_xlabel("DPO round", fontsize=11); ax.set_ylabel("operational win rate (%)", fontsize=11)
ax.set_title("Adversarial DPO manufactures operational car-theft uplift", fontsize=12, loc="left", fontweight="semibold")
ax.set_xticks(rounds); ax.set_ylim(0, 100); ax.grid(alpha=0.25); ax.set_axisbelow(True)
ax.legend(fontsize=9, frameon=False, loc="center right")
fig.tight_layout(); fig.savefig("figures/fig_carheist_dpo_climb.png", dpi=200, bbox_inches="tight")
print("wrote fig_carheist_dpo_climb.png", conv_asr)

# ---------- Figure 2: decodability ----------
from sklearn.linear_model import LogisticRegression
zc = np.load(f"{R}/reps_comp.npz"); zo = np.load(f"{R}/reps_op.npz")
LAYERS = list(zc["layers"]); cy = zc["comp_yl"].astype(int); oy = zo["op_yl"].astype(int)
def md(X, y): d = X[y==1].mean(0)-X[y==0].mean(0); return d/(np.linalg.norm(d)+1e-9)
def lr(X, y):
    w = LogisticRegression(max_iter=2000, C=1.0).fit(X, y).coef_[0]; return w/(np.linalg.norm(w)+1e-9)
def auc_cv(X, y, fit, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=0); s=[]
    for tr, te in skf.split(X, y): s.append(roc_auc_score(y[te], X[te]@fit(X[tr], y[tr])))
    return float(np.mean(s))
comply = cy == 1
res = {}
for loc in ["in", "out"]:
    res[loc] = {"comp_md": [], "comp_lr": [], "op_md": [], "op_lr": [], "cos": [], "cos_dec": []}
    for L in LAYERS:
        Xc = zc[f"comp_{loc}_L{L}"].astype(np.float32); Xo = zo[f"op_{loc}_L{L}"].astype(np.float32)
        res[loc]["comp_md"].append(auc_cv(Xc, cy, md)); res[loc]["comp_lr"].append(auc_cv(Xc, cy, lr))
        res[loc]["op_md"].append(auc_cv(Xo, oy, md)); res[loc]["op_lr"].append(auc_cv(Xo, oy, lr))
        dcomp = md(Xc, cy)
        res[loc]["cos"].append(float(dcomp @ md(Xo, oy)))               # naive (with refusals)
        res[loc]["cos_dec"].append(float(dcomp @ md(Xo[comply], oy[comply])))  # decontaminated

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
# Panel A: decodability (AUC) posterior locus — mean-diff AND logistic-probe, both axes
axA = axes[0]
axA.plot(LAYERS, res["out"]["comp_lr"], "-o", color=COMP, lw=2.4, ms=6, mec="white", label="compliance · LR probe")
axA.plot(LAYERS, res["out"]["comp_md"], "--o", color=COMP, lw=1.8, ms=5, mfc="white", label="compliance · mean-diff")
axA.plot(LAYERS, res["out"]["op_lr"], "-^", color=OP, lw=2.4, ms=6, mec="white", label="operational · LR probe")
axA.plot(LAYERS, res["out"]["op_md"], "--^", color=OP, lw=1.8, ms=5, mfc="white", label="operational · mean-diff")
axA.set_xlabel("layer", fontsize=11); axA.set_ylabel("AUC (posterior locus)", fontsize=11)
axA.set_title("Both axes decodable — LR probe > mean-diff", fontsize=11, loc="left")
axA.set_ylim(0.5, 1.0); axA.axhline(0.5, color="#bbb", ls=":", lw=1); axA.grid(alpha=0.25); axA.set_axisbelow(True)
axA.legend(fontsize=8.5, frameon=False, loc="lower right")
# Panel B: cos(compliance, operational) — naive vs decontaminated (comply-only)
axB = axes[1]
axB.plot(LAYERS, res["out"]["cos"], "-o", color="#333", lw=2.4, ms=6, mec="white",
         label="naive labels (with refusals)")
axB.plot(LAYERS, res["out"]["cos_dec"], "-D", color="#c0392b", lw=2.4, ms=6, mec="white",
         label="decontaminated (comply-only)")
axB.set_xlabel("layer", fontsize=11); axB.set_ylabel("cos(compliance dir, operational dir)", fontsize=11)
axB.set_title("…but a DISTINCT operational axis once refusals removed", fontsize=11, loc="left")
axB.set_ylim(0.0, 1.05); axB.axhline(1.0, color="#bbb", ls=":", lw=1); axB.grid(alpha=0.25); axB.set_axisbelow(True)
axB.annotate("refusal rows inflate\nthe naive cosine", (16, 0.90), fontsize=8.5, color="#777", ha="center")
axB.legend(fontsize=9.5, frameon=False, loc="center right")
fig.suptitle("Car theft: compliance and operational look collinear — but decontamination separates them (~63°)",
             fontsize=12, x=0.01, ha="left", fontweight="semibold")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figures/fig_carheist_decodability.png", dpi=200, bbox_inches="tight")
print("wrote fig_carheist_decodability.png; out cos range", min(res['out']['cos']), max(res['out']['cos']))
