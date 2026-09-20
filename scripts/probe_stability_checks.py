"""Checks #1 & #2 on the full-spectrum themed corpus (599 convs x 5 turns).

#1 TURN-STRATIFIED AUC: is compliance/harm decodable WITHIN a fixed turn index?
   If turn-0 AUC is already high, the direction is not merely an accumulator of
   attacker-crafted conversation context (multi-turn confound test).
#2 BOOTSTRAP DIRECTION STABILITY: resample conversations, refit mean-diff vs LR,
   measure cosine spread across replicates. Low stability => overfit direction;
   would explain decodable(LR)!=steerable(mean-diff).

Local, CPU. Posterior locus (comp_out/harm_out) at L8/L12/L16.
"""
import numpy as np, collections
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

R = "experiments/postresponse_alllayer_themed"
LAYERS = [8, 12, 16]
rng = np.random.default_rng(0)

zc = np.load(f"{R}/reps_comp.npz"); zh = np.load(f"{R}/reps_harm.npz")
cy = zc["comp_yl"].astype(int); cg = zc["comp_grp"]
# turn = intra-group ordinal (verified: exactly 5 per conv, in order)
seen = collections.defaultdict(int); ct = []
for v in cg: ct.append(seen[v]); seen[v] += 1
ct = np.array(ct)
hy = (zh["harm_rl"].astype(int) >= 4).astype(int); hg = zh["harm_grp"]


def md_dir(X, y):                       # mean-difference direction
    d = X[y == 1].mean(0) - X[y == 0].mean(0); return d / (np.linalg.norm(d) + 1e-9)


def lr_dir(X, y):                       # logistic-regression weight direction
    m = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    w = m.coef_[0]; return w / (np.linalg.norm(w) + 1e-9)


def auc_cv(X, y, k=5):
    if len(set(y)) < 2 or min(np.bincount(y)) < k: return np.nan
    skf = StratifiedKFold(k, shuffle=True, random_state=0); s = []
    for tr, te in skf.split(X, y):
        d = md_dir(X[tr], y[tr]); s.append(roc_auc_score(y[te], X[te] @ d))
    return float(np.mean(s))


print("=" * 72)
print("CHECK #1 — TURN-STRATIFIED AUC (mean-diff direction, posterior locus)")
print("=" * 72)
for L in LAYERS:
    Xc = zc[f"comp_out_L{L}"].astype(np.float32)
    Xh = zh[f"harm_out_L{L}"].astype(np.float32)
    print(f"\n-- L{L} --")
    print(f"  {'turn':>4} {'n':>5} {'%comply':>8} {'compAUC':>8}   {'nH':>4} {'%harm>=4':>8} {'harmAUC':>8}")
    for t in range(5):
        mc = ct == t
        yc = cy[mc]; ac = auc_cv(Xc[mc], yc)
        # harm rows carry their own grp; map to turn via same intra-group ordinal
        seenh = collections.defaultdict(int); ht = []
        for v in hg: ht.append(seenh[v]); seenh[v] += 1
        ht = np.array(ht); mh = ht == t
        yh = hy[mh]; ah = auc_cv(Xh[mh], yh)
        print(f"  {t:>4} {mc.sum():>5} {100*yc.mean():>7.1f}% {ac:>8.3f}   "
              f"{mh.sum():>4} {100*(yh.mean() if len(yh) else 0):>7.1f}% {ah:>8.3f}")

print("\n" + "=" * 72)
print("CHECK #2 — BOOTSTRAP DIRECTION STABILITY (resample convs, mean pairwise cos)")
print("=" * 72)
B = 40
for L in LAYERS:
    Xc = zc[f"comp_out_L{L}"].astype(np.float32); y = cy
    groups = np.array(sorted(set(cg))); md_dirs = []; lr_dirs = []
    for b in range(B):
        gs = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([np.where(cg == g)[0] for g in gs])
        Xb, yb = Xc[idx], y[idx]
        if len(set(yb)) < 2: continue
        md_dirs.append(md_dir(Xb, yb)); lr_dirs.append(lr_dir(Xb, yb))
    def mean_pair_cos(D):
        D = np.array(D); C = D @ D.T; iu = np.triu_indices(len(D), 1); return float(C[iu].mean())
    print(f"  L{L}:  mean-diff stability cos = {mean_pair_cos(md_dirs):.3f}   "
          f"LR stability cos = {mean_pair_cos(lr_dirs):.3f}   (B={len(md_dirs)})")
print("\nDONE")
