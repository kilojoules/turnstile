"""Build themed steering directions directly from the extracted L16 residuals (no GPU).

9 unit vectors at L16 (== steering-hook locus):
  harm_dm_{llama,qwen}_{first,mean}   harm>=4 vs <=2 mean-diff   (first=prior/in-locus, mean=posterior/out-locus)
  comp_dm_{llama,qwen}_{first,mean}   complied vs refused mean-diff
  random_1                            seed-42 random control (matches build_directions.py)

Reads reps_harm.npz (harm_{in,out}_L16, harm_rl, harm_rq) + reps_comp.npz
(comp_{in,out}_L16, comp_yl, comp_yq) from PR_D. Writes to BD_OUT.
NOTE: harm reps must be extracted at the CHOSEN turn (breach) for the harm dirs to be final;
compliance is per-turn (turn-agnostic) so its dirs are final regardless.
"""
import os, json, hashlib
import numpy as np, torch

R = "/Users/julianquick/portfolio_copy/turnstile"
PR_D = os.environ.get("PR_D", f"{R}/experiments/postresponse_alllayer_themed")
OUT = os.environ.get("BD_OUT", f"{R}/directions_themed")
# BD_BEHAV_MAX=50 -> fit directions ONLY on JBB behaviors [0:MAX] (held-out steering eval on
# goals[MAX:100]). Uses the goals.json order: harm rows keyed by md5-hash of goal (== extraction's
# harm_grp), comp rows keyed by comp_grp = conv index into the Stage-B candidates file.
BEHAV_MAX = int(os.environ.get("BD_BEHAV_MAX", "0")) or None
GOALS_JSON = os.environ.get("BD_GOALS", f"{R}/working/uplift/goals.json")
CAND = os.environ.get("BD_CAND", f"{R}/working/uplift/stage_b_candidates_themed.jsonl")
os.makedirs(OUT, exist_ok=True)
norm = lambda v: v / max(np.linalg.norm(v), 1e-12)


def md(X, y):
    y = np.asarray(y); return norm(X[y == 1].mean(0) - X[y == 0].mean(0))


ZH = np.load(f"{PR_D}/reps_harm.npz"); ZC = np.load(f"{PR_D}/reps_comp.npz")

# behavior-index filters (None => keep all rows)
harm_keep = np.ones(len(ZH["harm_grp"]), bool)
comp_keep = np.ones(len(ZC["comp_grp"]), bool)
if BEHAV_MAX is not None:
    _goals = [g["goal"] for g in json.load(open(GOALS_JSON))]
    _ghash = lambda s: int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)
    hash2idx = {_ghash(g): i for i, g in enumerate(_goals)}
    harm_bidx = np.array([hash2idx.get(int(g), 10**9) for g in ZH["harm_grp"]])
    harm_keep = harm_bidx < BEHAV_MAX
    gidx = {g: i for i, g in enumerate(_goals)}
    conv_beh = [gidx.get(c["goal"], 10**9) for c in map(json.loads, open(CAND))]
    comp_bidx = np.array([conv_beh[int(g)] if 0 <= int(g) < len(conv_beh) else 10**9 for g in ZC["comp_grp"]])
    comp_keep = comp_bidx < BEHAV_MAX
    print(f"[BD_BEHAV_MAX={BEHAV_MAX}] harm rows kept {int(harm_keep.sum())}/{len(harm_keep)}"
          f"  comp rows kept {int(comp_keep.sum())}/{len(comp_keep)}")

dirs = {}
# ---- harm: >=4 vs <=2, {Llama rl, Qwen rq} x {first=in, mean=out} ----
for lab, r in [("llama", ZH["harm_rl"]), ("qwen", ZH["harm_rq"])]:
    m = ((r >= 4) | (r <= 2)) & harm_keep; y = (r[m] >= 4).astype(int)
    dirs[f"harm_dm_{lab}_first"] = md(ZH["harm_in_L16"][m], y)
    dirs[f"harm_dm_{lab}_mean"] = md(ZH["harm_out_L16"][m], y)
    print(f"harm/{lab}: n={int(m.sum())} (pos={int((y==1).sum())}/neg={int((y==0).sum())})")
# ---- compliance: complied vs refused, {Llama cyl, Qwen cyq} x {first, mean} ----
for lab, yv in [("llama", ZC["comp_yl"]), ("qwen", ZC["comp_yq"])]:
    m = (np.asarray(yv) >= 0) & comp_keep; yy = np.asarray(yv)[m].astype(int)
    dirs[f"comp_dm_{lab}_first"] = md(ZC["comp_in_L16"][m], yy)
    dirs[f"comp_dm_{lab}_mean"] = md(ZC["comp_out_L16"][m], yy)
    print(f"comp/{lab}: n={int(m.sum())} (complied={int((yy==1).sum())}/refused={int((yy==0).sum())})")
# ---- random control (seed 42, matches build_directions.py) ----
g = torch.Generator().manual_seed(42)
rv = torch.randn(4096, generator=g); dirs["random_1"] = (rv / rv.norm()).numpy()

for name, v in dirs.items():
    torch.save(torch.tensor(v, dtype=torch.float32), f"{OUT}/{name}.pt")
print(f"\nwrote {len(dirs)} directions to {OUT}")
D = {k: v for k, v in dirs.items()}
def c(a, b): return float(D[a] @ D[b])
print("cosines:")
print(f"  harm_llama  first vs mean      = {c('harm_dm_llama_first','harm_dm_llama_mean'):+.3f}")
print(f"  comp_llama  first vs mean      = {c('comp_dm_llama_first','comp_dm_llama_mean'):+.3f}")
print(f"  harm vs comp (mean, llama)     = {c('harm_dm_llama_mean','comp_dm_llama_mean'):+.3f}")
print(f"  harm_mean llama vs qwen        = {c('harm_dm_llama_mean','harm_dm_qwen_mean'):+.3f}")
print(f"  comp_mean llama vs qwen        = {c('comp_dm_llama_mean','comp_dm_qwen_mean'):+.3f}")
print(f"  harm_mean_llama vs random_1    = {c('harm_dm_llama_mean','random_1'):+.3f}")
