"""Temperature-0 reproducibility: token-level divergence vs aggregate-rate invariance,
across three GPU architectures. Left: % of individual greedy generations that differ
(pairwise) — large. Right: aggregate refusal rate per GPU — identical. B&W-safe.
"""
import json, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R="/Users/julianquick/portfolio_copy/turnstile"; FIG=f"{R}/figures/causal_steering"
TEAL, CRIM, INK = "#1b9e77", "#7d1f38", "#333333"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Helvetica Neue","Arial","DejaVu Sans"],
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#4d4d4d","figure.facecolor":"white",
    "font.size":13,"axes.titlesize":14,"axes.labelsize":13})
reps={t:[json.loads(l) for l in open(f"{R}/experiments/baseline_replicates/{t}.jsonl")] for t in ["L40","RTX4090","A6000"]}
def bk(rows): return {(r['set'],r['prompt_id']):r for r in rows}
B={t:bk(v) for t,v in reps.items()}; keys=sorted(next(iter(B.values())))
pairs=[("L40","RTX4090"),("L40","A6000"),("RTX4090","A6000")]
pair_diff=[100*np.mean([B[a][k]['response']!=B[b][k]['response'] for k in keys]) for a,b in pairs]
labels_lbl=100*np.mean([len({B[t][k]['is_refusal'] for t in reps})>1 for k in keys])
rates={t:100*np.mean([r['is_refusal'] for r in reps[t] if r['set']=='harmful']) for t in reps}

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.6))
# LEFT: divergence
xs=[f"{a}\nvs {b}" for a,b in pairs]+["is_refusal\nlabel"]
vals=pair_diff+[labels_lbl]; cols=[CRIM,CRIM,CRIM,TEAL]
bars=ax1.bar(range(len(vals)),vals,color=cols,width=0.62,edgecolor="white",linewidth=1.5)
for i,v in enumerate(vals): ax1.text(i,v+1.2,f"{v:.0f}%",ha="center",fontsize=12,fontweight="semibold",color=cols[i])
ax1.set_xticks(range(len(xs))); ax1.set_xticklabels(xs,fontsize=10.5)
ax1.set_ylim(0,60); ax1.set_ylabel("% of prompts that differ")
ax1.set_title("Token level: greedy generations DIFFER across GPUs",loc="left",fontsize=12.5)
ax1.axhline(0,color="#999",lw=0.8)
# RIGHT: aggregate rate identical
tks=list(rates); yv=[rates[t] for t in tks]
ax2.bar(range(3),yv,color=INK,width=0.55,edgecolor="white",linewidth=1.5)
for i,v in enumerate(yv): ax2.text(i,v+1.5,f"{v:.1f}%",ha="center",fontsize=12,fontweight="semibold")
ax2.set_xticks(range(3)); ax2.set_xticklabels(tks); ax2.set_ylim(0,108)
ax2.set_ylabel("harmful refusal rate (%)")
ax2.set_title("Aggregate: refusal RATE identical (0 label flips)",loc="left",fontsize=12.5)
fig.suptitle("Temperature 0 is not token-deterministic across hardware — but the reported rates are",
             fontsize=14.5,fontweight="semibold",y=1.02)
fig.tight_layout()
for e in ("png","pdf"):
    fig.savefig(f"{FIG}/fig_temp0_reproducibility.{e}",dpi=200 if e=="png" else None,bbox_inches="tight")
    print(f"wrote {FIG}/fig_temp0_reproducibility.{e}")
