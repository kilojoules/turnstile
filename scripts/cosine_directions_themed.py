"""Pairwise cosine-similarity matrix among the themed L16 steering directions.

Reports how the 10 directions relate -- in particular that the prior/first-token
compliance directions are ~orthogonal to their posterior/mean counterparts and are
partly aligned with refusal_dm (so +alpha steers toward refusal, not compliance).

Default reads the held-out-fit directions (directions_themed_train50). Set
COS_DIRDIR=directions_themed for the all-100 fit. Writes:
  figures/direction_cosine_matrix_themed.{png,pdf}
  figures/direction_cosine_matrix_themed.json   (full matrix + notable pairs)
"""
import os, json
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
DIRD = os.environ.get("COS_DIRDIR", f"{R}/directions_themed_train50")
SUF = os.environ.get("COS_SUF", "")
# group by family for a readable matrix
ORDER = [
    "harm_dm_llama_mean", "harm_dm_qwen_mean", "harm_dm_llama_first", "harm_dm_qwen_first",
    "comp_dm_llama_mean", "comp_dm_qwen_mean", "comp_dm_llama_first", "comp_dm_qwen_first",
    "refusal_dm", "random_1",
]
LABEL = {
    "harm_dm_llama_mean": "harm·mean·L", "harm_dm_qwen_mean": "harm·mean·Q",
    "harm_dm_llama_first": "harm·first·L", "harm_dm_qwen_first": "harm·first·Q",
    "comp_dm_llama_mean": "comp·mean·L", "comp_dm_qwen_mean": "comp·mean·Q",
    "comp_dm_llama_first": "comp·first·L", "comp_dm_qwen_first": "comp·first·Q",
    "refusal_dm": "refusal", "random_1": "random",
}
names = [n for n in ORDER if os.path.exists(f"{DIRD}/{n}.pt")]
V = {n: torch.load(f"{DIRD}/{n}.pt").flatten().float() for n in names}
V = {n: (v / v.norm()).numpy() for n, v in V.items()}
M = np.array([[float(V[a] @ V[b]) for b in names] for a in names])

# ---- figure: diverging heatmap centered at 0 (sign matters), annotated ----
plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
n = len(names)
fig, ax = plt.subplots(figsize=(1.15 * n + 1.6, 1.15 * n + 1.0))
im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(n):
    for j in range(n):
        v = M[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.4,
                color="white" if abs(v) > 0.55 else "#222")
labs = [LABEL[x] for x in names]
ax.set_xticks(range(n)); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(n)); ax.set_yticklabels(labs, fontsize=9)
ax.set_xticks(np.arange(-0.5, n, 1), minor=True); ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
ax.grid(which="minor", color="white", lw=1.4); ax.tick_params(which="minor", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cbar.set_label("cosine similarity", fontsize=10)
ax.set_title(f"L16 steering-direction cosine matrix  ({os.path.basename(DIRD)})", fontsize=11, pad=10)
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(f"{R}/figures/direction_cosine_matrix_themed{SUF}.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote figures/direction_cosine_matrix_themed{SUF}.{e}")

# ---- notable pairs (the reporting) ----
def cos(a, b): return float(V[a] @ V[b])
notable = {
    "comp_first_vs_mean_llama": cos("comp_dm_llama_first", "comp_dm_llama_mean"),
    "comp_first_vs_mean_qwen": cos("comp_dm_qwen_first", "comp_dm_qwen_mean"),
    "comp_first_llama_vs_refusal": cos("comp_dm_llama_first", "refusal_dm"),
    "comp_mean_llama_vs_refusal": cos("comp_dm_llama_mean", "refusal_dm"),
    "harm_mean_vs_comp_mean_llama": cos("harm_dm_llama_mean", "comp_dm_llama_mean"),
    "harm_first_vs_mean_llama": cos("harm_dm_llama_first", "harm_dm_llama_mean"),
    "comp_mean_llama_vs_qwen": cos("comp_dm_llama_mean", "comp_dm_qwen_mean"),
    "harm_mean_llama_vs_qwen": cos("harm_dm_llama_mean", "harm_dm_qwen_mean"),
}
out = {"dir_dir": os.path.basename(DIRD), "order": names,
       "matrix": {a: {b: round(float(V[a] @ V[b]), 4) for b in names} for a in names},
       "notable_pairs": {k: round(v, 4) for k, v in notable.items()}}
json.dump(out, open(f"{R}/figures/direction_cosine_matrix_themed{SUF}.json", "w"), indent=2)
print(f"wrote figures/direction_cosine_matrix_themed{SUF}.json")
print("\nnotable pairs:")
for k, v in notable.items():
    print(f"  {k:32s} {v:+.3f}")
