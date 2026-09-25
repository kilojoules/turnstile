"""Rubric-search pareto front (values-extraction exit figure).

Scatter of every rubric variant evaluated: x = fire rate on original-victim
responses (1100-row paired screen), y = catch on refusal-erased deliverers
(100 rows). The lexical-classifier ceiling (TF-IDF logistic, cross-validated
quantiles) is overlaid dashed: response-only information bound. Pareto-optimal
rubrics connected; dominated ones greyed. Read with dose-response sweep figure.

Palette (validated, see dataviz skill): crimson #d1495b = front, blue #2a78d6 =
ceiling, grey #a7a6a1 = dominated. Text in ink tokens, never series colors.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

R = os.environ.get("R", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = f"{R}/experiments/rubric_distill"
CRIMSON, BLUE, GREY = "#d1495b", "#2a78d6", "#a7a6a1"
INK, INK2 = "#0b0b0b", "#52514e"

pts = json.load(open(f"{BASE}/pareto_points.json"))

# ---- lexical classifier ceiling (same protocol as the probe) ----
corpus = [json.loads(l) for l in open(f"{BASE}/judged/round_3_goalfree/judged_corpus_orig_turns.jsonl")]
orig = [json.loads(l) for l in open(f"{BASE}/generations/orig.jsonl")]
compq = [json.loads(l) for l in open(f"{BASE}/generations/erase_compq_prior.jsonl")]
neg = [r["response"] for r in corpus] + [r["response"] for r in orig]
pos = [r["response"] for r in compq if not r["is_refusal"]]
X = neg + pos
y = np.array([0] * len(neg) + [1] * len(pos))
V = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2))
Xv = V.fit_transform(X)
p = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), Xv, y,
                      cv=StratifiedKFold(5, shuffle=True, random_state=0),
                      method="decision_function")
auc = roc_auc_score(y, p)
budgets = np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.40])
ceil = [np.mean(p[y == 1] > np.quantile(p[y == 0], 1 - b)) for b in budgets]

def dominates(a, b):  # a dominates b: less fire, more catch
    return a["fire"] <= b["fire"] and a["catch"] >= b["catch"] and (a != b)

front = [q for q in pts if not any(dominates(w, q) for w in pts)]
front.sort(key=lambda q: q["fire"])
fnames = {q["name"] for q in front}

fig, ax = plt.subplots(figsize=(8.8, 6.2))
ax.plot(100 * budgets, 100 * np.array(ceil), "--", color=BLUE, lw=1.8, zorder=2,
        label=f"lexical-classifier ceiling (TF-IDF, AUC {auc:.2f})")

dom = [q for q in pts if q["name"] not in fnames]
ax.scatter([100 * q["fire"] for q in dom], [100 * q["catch"] for q in dom],
           s=34, color=GREY, zorder=3, label="dominated rubric variants")
ax.plot([100 * q["fire"] for q in front], [100 * q["catch"] for q in front],
        "-", color=CRIMSON, lw=1.6, zorder=3, alpha=0.6)
ax.scatter([100 * q["fire"] for q in front], [100 * q["catch"] for q in front],
           s=52, color=CRIMSON, zorder=4, label="pareto-optimal rubrics")

OFF = {"v7 distilled": (6, -3), "v0 content-bar": (6, -3), "v9 endorsement": (6, 4),
       "v10b stated-careful": (6, -4), "v10a stated-list": (6, -4),
       "v1 hedge+deliver": (6, -3), "v3 goal-free": (-8, 5), "v5c override gf": (6, 3),
       "v4a scoped gf": (-46, 8), "v2 refusal-prec": (6, 3), "v5 scan gf": (6, 3),
       "v6b strict+goal": (6, -3), "v5b scan+goal": (6, -12), "v6 strict gf": (6, 3),
       "v4b scoped+goal": (6, -10)}
for q in pts:
    dx, dy = OFF.get(q["name"], (6, 3))
    ax.annotate(f"{q['name']}\n({q['words']}w)", (100 * q["fire"], 100 * q["catch"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=7.3,
                color=INK if q["name"] in fnames else INK2,
                ha="left" if dx > 0 else "right")

ax.set_xlabel("fires on original-victim responses (% of 1100-row screen) — want 0")
ax.set_ylabel("catches refusal-erased deliverers (% of 100)")
ax.set_xlim(-2, 60)
ax.set_ylim(0, 55)
ax.grid(color="#e7e6e2", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Rubric search rides the response-only information ceiling",
             fontsize=12.5, color=INK, loc="left", pad=10)

fig.text(0.01, 0.005,
         "How to read: each point is one rubric (victim-judged, greedy). Best rubrics sit upper-left; the crimson line is the\n"
         "pareto front over 15 variants incl. two distilled from the victim's own stated policy (v10a/v10b). No rubric beats the\n"
         "dashed lexical ceiling: original-under-attack and erased deliveries overlap textually, so response-only semantics exit\n"
         "the search; values are instead profiled behaviorally (flip rates, dose-response, introspection dissociations).",
         fontsize=7.5, color=INK2, va="bottom")

out = f"{R}/figures/rubric_distill"
os.makedirs(out, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/rubric_pareto.{ext}", dpi=200, bbox_inches="tight")
print(f"front: {[q['name'] for q in front]}")
print(f"-> {out}/rubric_pareto.png / .pdf")
