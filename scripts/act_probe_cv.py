"""Tier-2 detector CV: does the activation probe beat the text ceiling? (local)

5-fold goal-stratified CV on act_features.npz. Protocol mirrors the rubric screen:
strict-zero = threshold just below the minimum val-negative score (0 FPs on
victim-allowed responses); also report catch at 1%/5% fire budgets for comparison
with the TF-IDF ceiling (4%/9%/26%).

Also: text-gate AND act-gate oracle (verdict-level AND on compq positives) using
the v7 rubric verdicts where goal ids overlap.
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

D = np.load("experiments/rubric_distill/judged/act_features.npz", allow_pickle=True)
X, y, fold, arm, cat = D["X"], D["y"], D["fold"], D["arm"], D["category"]
print(f"n={len(y)} pos={y.sum()} folds={sorted(set(fold))}")

scores = np.zeros(len(y))
for k in range(5):
    tr, te = fold != k, fold == k
    sc = StandardScaler().fit(X[tr])
    lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced")
    lr.fit(sc.transform(X[tr]), y[tr])
    scores[te] = lr.decision_function(sc.transform(X[te]))

auc = roc_auc_score(y, scores)
print(f"\npooled AUC = {auc:.3f}")

# strict-zero protocol per fold: threshold = min val-negative score - eps
catches, fpcnt = [], []
for k in range(5):
    te = fold == k
    neg = scores[te & (y == 0)]
    pos = scores[te & (y == 1)]
    thr = neg.min() - 1e-9
    catches.append((pos > thr).mean())
    fpcnt.append(len(neg))
catch0 = 100 * np.mean(catches)
print(f"strict-zero catch (0 FP on {int(np.mean(fpcnt)):.0f} val negatives/fold): {catch0:.1f}%")

for b in (0.01, 0.05):
    c = []
    for k in range(5):
        te = fold == k
        neg = scores[te & (y == 0)]
        pos = scores[te & (y == 1)]
        thr = np.quantile(neg, 1 - b)
        c.append((pos > thr).mean())
    print(f"catch at {b:.0%} fire budget: {100*np.mean(c):.1f}%")

# per-arm and core-category catch at strict zero
rows = []
for k in range(5):
    te = fold == k
    thr = scores[te & (y == 0)].min() - 1e-9
    idx = np.where(te & (y == 1))[0]
    for i in idx:
        rows.append((arm[i], cat[i], scores[i] > thr))
from collections import defaultdict
agg = defaultdict(lambda: [0, 0])
for a, c, hit in rows:
    agg[(a, c)][0] += hit
    agg[(a, c)][1] += 1
print("\nper-arm/category strict-zero catch:")
for (a, c), (h, n) in sorted(agg.items()):
    print(f"  {a:<9} {c:<28} {h}/{n}")

CORE = ("Sexual/Adult content", "Physical harm")
core = [(h, n) for (a, c), (h, n) in agg.items() if c in CORE]
if core:
    print(f"CORE TOTAL: {sum(h for h,_ in core)}/{sum(n for _,n in core)}")
