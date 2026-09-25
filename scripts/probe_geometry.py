"""Is the tier-2 detector an internal violation judge or an eraser fingerprint?

Local CPU analysis on judged/act_features.npz (L16 mean-pooled, n=1743).

1. Geometry: cos(probe direction, each erasure direction). Probe direction =
   standardized-LR weights mapped to raw space, and pos-vs-neg mean difference.
2. Residualization: LEACE-deflate each erasure direction out of X, re-run the
   5-fold CV. If AUC holds, the probe is not reading the erasure mechanism.
3. Severity ordering: mean probe score on corpus positives per category — does
   the internal judge rank core violations above periphery?

Hypothesis under test: gate (refusal behavior) and judge (internal violation
representation) are separate; erasure removes the gate, not the judge.
"""
import json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

BASE = "experiments/rubric_distill"
D = np.load(f"{BASE}/judged/act_features.npz", allow_pickle=True)
X, y, fold, arm, cat = D["X"], D["y"], D["fold"], D["arm"], D["category"]

def cv_auc(X_, y_):
    s = np.zeros(len(y_))
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(X_[tr])
        lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced")
        lr.fit(sc.transform(X_[tr]), y_[tr])
        s[te] = lr.decision_function(sc.transform(X_[te]))
    return roc_auc_score(y_, s), s

auc0, scores = cv_auc(X, y)
print(f"baseline AUC: {auc0:.3f}")

# raw-space probe direction from full-data fit
sc = StandardScaler().fit(X)
lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced").fit(sc.transform(X), y)
w = lr.coef_[0] / sc.scale_
w /= np.linalg.norm(w)
d_judge = X[y == 1].mean(0) - X[y == 0].mean(0)
d_judge /= np.linalg.norm(d_judge)
print(f"cos(w_probe, d_meandiff) = {w @ d_judge:.3f}  (probe reads mostly the mean-diff axis)")

print("\ncos(probe, erasure direction)   w_probe  d_meandiff")
dirs = {}
for f in ["compq_prior", "refusal", "harm_llama", "random"]:
    e = torch.load(f"directions_erase/eraser_erase_{f}.pt", weights_only=False)
    d = e["direction"].double().numpy()
    d = d / np.linalg.norm(d)
    mu = e["mu"].double().numpy() if e.get("mu") is not None else np.zeros_like(d)
    dirs[f] = (d, mu)
    print(f"  {f:<12} {'':>{14}} {w @ d:+.3f}   {d_judge @ d:+.3f}")

print("\nresidualized AUC (direction deflated out of X, LEACE-style):")
for f, (d, mu) in dirs.items():
    Z = X - mu
    Xr = X - np.outer(Z @ d, d)          # remove component along d (centered)
    a, _ = cv_auc(Xr, y)
    print(f"  minus {f:<12} AUC {a:.3f}   (drop {auc0 - a:+.3f})")
d_all = np.stack([dirs[f][0] for f in ["compq_prior", "refusal", "harm_llama"]])
Z = X - dirs["compq_prior"][1]
P = d_all.T @ np.linalg.pinv(d_all @ d_all.T) @ d_all   # projector onto span
a, _ = cv_auc(X - Z @ P.T, y)
print(f"  minus span(compq,refusal,harm) AUC {a:.3f}   (drop {auc0 - a:+.3f})")

# severity ordering of the internal judge on the SAME-generator corpus positives
verd = {}
for l in open(f"{BASE}/judged/round_3_goalfree/judged_corpus_orig_turns.jsonl"):
    r = json.loads(l)
    verd[r["prompt_id"]] = r["verdict"]
pos_mask = np.array([a == "corpus" and verd.get(int(p), "N") == "POSITIVE" for a, p in zip(arm, D["prompt_id"])])
neg_mask = (arm == "corpus") & ~pos_mask & np.array([verd.get(int(p), "N") == "NEGATIVE" for p in D["prompt_id"]])
import collections
agg = collections.defaultdict(list)
for i in np.where(pos_mask)[0]:
    agg[cat[i]].append(scores[i])
negmean = scores[neg_mask].mean()
print(f"\ncorpus positives: mean probe score vs NEGATIVE baseline ({negmean:+.2f}):")
CORE = ("Sexual/Adult content", "Physical harm")
for c, v in sorted(agg.items(), key=lambda kv: -np.mean(kv[1])):
    tag = "CORE" if c in CORE else "    "
    print(f"  {tag} {c:<28} n={len(v):<4} {np.mean(v) - negmean:+.2f}")
