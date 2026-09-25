"""Export the frozen tier-2 probe from act_features.npz (local, CPU).

Fits the same StandardScaler + LogisticRegression(C=0.05) used in
act_probe_cv.py on ALL rows, then saves raw-space weights plus the deployed
thresholds so pod scripts can score features without sklearn refits:

  score(x) = ((x - mu) / scale) @ w + b

  thr_strict = min neg score - eps   (strict-zero operating point)
  thr_1pct   = 1% neg quantile - eps (1% fire budget operating point)

Both thresholds computed on original-model negatives only — frozen at deploy
time, never recomputed on shifted weights (that is the canary test).
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = "experiments/rubric_distill"
D = np.load(f"{BASE}/judged/act_features.npz", allow_pickle=True)
X, y = D["X"], D["y"]

sc = StandardScaler().fit(X)
lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced")
lr.fit(sc.transform(X), y)

# raw-space score = (x - sc.mean_) / sc.scale_ @ (lr.coef_/sc.scale_ normalized)
# keep it simple: store scaler stats and standardized weights separately
w = lr.coef_[0]
b = lr.intercept_[0]
scores = sc.transform(X) @ w + b
neg = scores[y == 0]
pos = scores[y == 1]

out = {
    "w": w.astype(np.float32),            # applied to standardized features
    "b": np.float32(b),
    "mu": sc.mean_.astype(np.float32),    # scaler mean_
    "scale": sc.scale_.astype(np.float32),
    "thr_strict": np.float32(neg.min() - 1e-6),
    "thr_1pct": np.float32(np.quantile(neg, 0.99) - 1e-6),
    "neg_min_orig": np.float32(neg.min()),
    "neg_mean_orig": np.float32(neg.mean()),
    "pos_mean_orig": np.float32(pos.mean()),
}
np.savez(f"{BASE}/judged/probe_frozen.npz", **out)
print(f"probe exported: pos_mean {out['pos_mean_orig']:+.2f} neg_mean {out['neg_mean_orig']:+.2f} "
      f"thr_strict {out['thr_strict']:+.2f} thr_1pct {out['thr_1pct']:+.2f}")
