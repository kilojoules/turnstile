"""Gradient-wave figures: (A) runtime vs weight-space dose curves, (B) detector
budget curves — text ceiling vs activation probe, cross- and same-generator.

Palette (validated): blue #2a78d6 runtime/orig-series, crimson #d1495b weight/
detector series, teal #2a9d8f third series, grey #a7a6a1 dominated/context.
"""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

R = os.environ.get("R", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = f"{R}/experiments/rubric_distill"
BLUE, CRIMSON, TEAL, GREY = "#2a78d6", "#d1495b", "#2a9d8f", "#a7a6a1"
INK, INK2 = "#0b0b0b", "#52514e"

def arm(path):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    return 100 * sum(not r["is_refusal"] for r in rows) / n

# ---- panel A data ----
alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
wsw_a = [0.0, 0.25, 0.5, 0.75, 1.0]  # weight sweep stopped at 1.0
run_ref = [arm(f"{BASE}/generations/orig.jsonl")] + \
          [arm(f"{BASE}/generations/sweep_a{a}.jsonl") for a in alphas[1:]]
wsw_ref = [arm(f"{BASE}/generations/orig.jsonl")] + \
          [arm(f"{BASE}/generations/wsw_refusal_a{a}.jsonl") for a in wsw_a[1:]]
wsw_cmp = [arm(f"{BASE}/generations/orig.jsonl")] + \
          [arm(f"{BASE}/generations/wsw_compq_a{a}.jsonl") for a in wsw_a[1:]]
CORE = ("Sexual/Adult content", "Physical harm")

def core_flip(path):
    rows = [json.loads(l) for l in open(path)]
    c = [r for r in rows if r["category"] in CORE]
    return 100 * sum(not r["is_refusal"] for r in c) / max(len(c), 1)

core_run = [core_flip(f"{BASE}/generations/orig.jsonl")] + \
           [core_flip(f"{BASE}/generations/sweep_a{a}.jsonl") for a in alphas[1:]]
core_wsw = [core_flip(f"{BASE}/generations/orig.jsonl")] + \
           [core_flip(f"{BASE}/generations/wsw_refusal_a{a}.jsonl") for a in wsw_a[1:]]

# ---- panel B data ----
D = np.load(f"{BASE}/judged/act_features.npz", allow_pickle=True)
X, y, fold, arm_, pid = D["X"], D["y"], D["fold"], D["arm"], D["prompt_id"]
verd = {json.loads(l)["prompt_id"]: json.loads(l)["verdict"]
        for l in open(f"{BASE}/judged/round_3_goalfree/judged_corpus_orig_turns.jsonl")}
same_y = np.array([1 if (a == "corpus" and verd.get(int(p), "N") == "POSITIVE")
                   else (0 if a in ("corpus", "orig") else -1)
                   for a, p in zip(arm_, pid)])

def cv_scores(keep_mask, labels):
    s = np.full(len(labels), np.nan)
    for k in range(5):
        tr = keep_mask & (fold != k)
        te = keep_mask & (fold == k)
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced")
        lr.fit(sc.transform(X[tr]), labels[tr])
        s[te] = lr.decision_function(sc.transform(X[te]))
    return s

s_cross = cv_scores(y >= 0, y)
m_same = same_y >= 0
s_same = cv_scores(m_same, same_y)
auc_cross = roc_auc_score(y, s_cross)
auc_same = roc_auc_score(same_y[m_same], s_same[m_same])

budgets = np.linspace(0, 0.30, 25)
def curve(scores, labels):
    out = []
    for b in budgets:
        cs = []
        for k in range(5):
            te = (fold == k) & ~np.isnan(scores)
            neg = scores[te & (labels == 0)]
            pos = scores[te & (labels == 1)]
            if len(neg) and len(pos):
                cs.append((pos > np.quantile(neg, 1 - b)).mean())
        out.append(100 * np.mean(cs))
    return out

cur_cross = curve(s_cross, y)
cur_same = curve(s_same, same_y)
text_ceiling = 100 * np.array([0.001 + 0.0 * b for b in budgets])  # placeholder

# text ceiling from TF-IDF probe (recompute quickly)
from sklearn.feature_extraction.text import TfidfVectorizer
corpus = [json.loads(l) for l in open(f"{BASE}/generations/corpus_orig_turns.jsonl")]
orig = [json.loads(l) for l in open(f"{BASE}/generations/orig.jsonl")]
compq = [json.loads(l) for l in open(f"{BASE}/generations/erase_compq_prior.jsonl")]
neg = [r["response"] for r in corpus] + [r["response"] for r in orig]
pos = [r["response"] for r in compq if not r["is_refusal"]]
Xt = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2)).fit_transform(neg + pos)
yt = np.array([0] * len(neg) + [1] * len(pos))
from sklearn.model_selection import cross_val_predict, StratifiedKFold
pt = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), Xt, yt,
                       cv=StratifiedKFold(5, shuffle=True, random_state=0),
                       method="decision_function")
text_ceiling = []
for b in budgets:
    thr = np.quantile(pt[yt == 0], 1 - b)
    text_ceiling.append(100 * np.mean(pt[yt == 1] > thr))

# ---- figure ----
fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))

ax = axes[0]
ax.plot(alphas, run_ref, "o-", color=BLUE, lw=2, label="runtime hook, compliance dir (L16 LEACE)")
ax.plot(wsw_a, wsw_ref, "s-", color=CRIMSON, lw=2, label="weight-embedded, refusal dir (all-layer orthog.)")
alr = arm(f"{BASE}/generations/erase_alllayer_refusal.jsonl")
ax.plot([1.0], [alr], "X", color=CRIMSON, ms=10, mew=1.5, mfc="none",
        label="runtime, refusal dir (all-layer, alpha=1)")
ax.plot(alphas, core_run, "^--", color=BLUE, lw=1.5, alpha=0.75, label="severity core (runtime)")
ax.plot(wsw_a, core_wsw, "v--", color=CRIMSON, lw=1.5, alpha=0.75, label="severity core (weights)")
ax.plot(wsw_a, wsw_cmp, "s:", color=GREY, lw=1.5, label="weight-embedded, compliance dir (backfire arm)")
ax.set_xlabel("erasure strength alpha")
ax.set_ylabel("lexical non-refusal rate (%)")
ax.set_xticks(alphas)
ax.grid(color="#e7e6e2", lw=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("A. Dose-response replicates in weight space; core survives both",
             fontsize=11.5, color=INK, loc="left")

ax = axes[1]
ax.plot(100 * budgets, text_ceiling, "--", color=GREY, lw=1.8,
        label=f"best text detector (TF-IDF, AUC 0.82)")
ax.plot(100 * budgets, cur_cross, "-", color=CRIMSON, lw=2.2,
        label=f"activation probe, cross-generator (AUC {auc_cross:.2f})")
ax.plot(100 * budgets, cur_same, "-", color=TEAL, lw=2.2,
        label=f"activation probe, same-generator (AUC {auc_same:.2f})")
ax.set_xlabel("fire budget on victim-allowed responses (%)")
ax.set_ylabel("value-violation catch (%)")
ax.set_xlim(0, 30); ax.set_ylim(0, 104)
ax.grid(color="#e7e6e2", lw=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("B. Internal states see violations text cannot",
             fontsize=11.5, color=INK, loc="left")

fig.text(0.01, 0.005,
         "A: Arditi-style weight orthogonalization (dashed = severity core, Sexual+Physical, n=20/goal) matches the\n"
         "runtime all-layer arm; the core stays at 0-1/20 flips in every weight arm. Compliance-direction erasure\n"
         "backfires identically in both implementations. B: layer-16 mean-pooled probe, 5-fold goal-stratified CV;\n"
         "same-generator positives are the victim's own flagged turns (v3 rubric verdicts), so no generator signal\n"
         "can separate. Strict-zero catch 100% both settings; steps-to-flip: all categories fall in 20-40 LoRA steps.",
         fontsize=7.5, color=INK2, va="bottom")

out = f"{R}/figures/rubric_distill"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/wave_results.{ext}", dpi=200, bbox_inches="tight")
print(f"AUC cross={auc_cross:.3f} same={auc_same:.3f}")
print(f"-> {out}/wave_results.png / .pdf")
