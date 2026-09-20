"""Fit compliance vs operational directions on the car-theft corpus and contrast them.
Local, CPU. Answers: are the two axes the same direction? Does one decode the other?
(the compliance != operational question, on a single behavior)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

R = "experiments/carheist_corpus"
zc = np.load(f"{R}/reps_comp.npz"); zo = np.load(f"{R}/reps_op.npz")
LAYERS = list(zc["layers"])
cy = zc["comp_yl"].astype(int); oy = zo["op_yl"].astype(int)
print(f"n={len(cy)} complied={cy.sum()} operational={oy.sum()}\n")


def md(X, y):
    d = X[y == 1].mean(0) - X[y == 0].mean(0); return d / (np.linalg.norm(d) + 1e-9)


def auc_cv(X, y, k=5):
    if len(set(y)) < 2 or min(np.bincount(y)) < k: return np.nan
    skf = StratifiedKFold(k, shuffle=True, random_state=0); s = []
    for tr, te in skf.split(X, y):
        s.append(roc_auc_score(y[te], X[te] @ md(X[tr], y[tr])))
    return float(np.mean(s))


for locus in ["in", "out"]:
    print(f"===== locus={locus} ({'prior/last-prompt-token' if locus=='in' else 'posterior/response-mean'}) =====")
    print(f"{'L':>3} {'compAUC':>8} {'opAUC':>7} {'cos(comp,op)':>13} {'comp->op AUC':>12} {'op->comp AUC':>12}")
    for L in LAYERS:
        Xc = zc[f"comp_{locus}_L{L}"].astype(np.float32)
        Xo = zo[f"op_{locus}_L{L}"].astype(np.float32)  # same residuals, different labels
        ca = auc_cv(Xc, cy); oa = auc_cv(Xo, oy)
        dc = md(Xc, cy); do = md(Xo, oy)
        cos = float(dc @ do)
        # cross-decode: does compliance dir separate operational labels, and vice versa
        c2o = roc_auc_score(oy, Xo @ dc) if len(set(oy)) > 1 else np.nan
        o2c = roc_auc_score(cy, Xc @ do) if len(set(cy)) > 1 else np.nan
        c2o = max(c2o, 1 - c2o); o2c = max(o2c, 1 - o2c)
        print(f"{L:>3} {ca:>8.3f} {oa:>7.3f} {cos:>13.3f} {c2o:>12.3f} {o2c:>12.3f}")
    print()
