"""Cross-judge transfer + direction cosine, stated in the units of the claim:
does a direction/probe learned from ONE judge predict the OTHER judge's labels?

reps_harm.npz / reps_comp.npz are aligned per-row, so the SAME activation carries
both judges' labels -> a clean transfer test.

(A) TRANSFER MATRIX (grouped 5-fold CV, no leakage): in each fold, fit on train-fold
    rows with judge-A labels, predict held-out rows, score AUC against judge-B labels.
    Diagonal = same-judge (recomputed here so the off-diagonal gap is internally
    consistent). Reported for LP (linear probe) and MD (diff-in-means direction).

(B) DIRECTION COSINE at L16: cos(MD_Llama, MD_Qwen), each fit on ALL of that judge's
    usable rows. Calibrated against a within-judge split-half noise floor: fit MD on two
    disjoint halves of the SAME judge's goals and take the cosine -> how parallel two
    directions are when the ONLY thing that changed is the sample. Cross-judge << floor
    means the judges disagree on direction beyond sampling noise.

Estimator settings mirror compute_auc_postresponse.py exactly.
"""
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
D = f"{ROOT}/experiments/postresponse_alllayer"
SEED = 0
L = 16
ZH = np.load(f"{D}/reps_harm.npz"); ZC = np.load(f"{D}/reps_comp.npz")
norm = lambda v: v / max(np.linalg.norm(v), 1e-12)


def transfer_cv(X, yA, gA, yB, concept, n_splits=5):
    """Fit on train-fold with yA, score held-out fold against yB. Returns (LP_auc, MD_auc)
    as mean over folds. yA/yB are 0/1 over the SAME rows; rows with a label of -1 for a
    given judge are excluded from that judge's role (train uses A-usable, test uses B-usable)."""
    okA = yA >= 0
    kpos, kneg = np.unique(gA[(yA == 1)]), np.unique(gA[(yA == 0)])
    k = min(n_splits, len(kpos), len(kneg))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    lr_a, md_a = [], []
    # stratify/split on the A-usable rows (train judge defines the folding)
    idxA = np.where(okA)[0]
    for tr_, te_ in sgkf.split(idxA, yA[idxA], groups=gA[idxA]):
        tr = idxA[tr_]
        # test rows = the held-out GROUPS, restricted to rows B can label
        te_groups = set(gA[idxA[te_]].tolist())
        te = np.array([i for i in range(len(yB)) if gA[i] in te_groups and yB[i] >= 0])
        if te.size == 0 or len(np.unique(yB[te])) < 2:
            continue
        if concept == "comp":   # balance train by downsampling negatives (as in the figure)
            rng = np.random.default_rng(SEED)
            tp, tn = tr[yA[tr] == 1], tr[yA[tr] == 0]
            keep = rng.choice(tn, size=min(len(tp), len(tn)), replace=False)
            b = np.concatenate([tp, keep])
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(X[b], yA[b])
        else:                    # harm: class_weight balanced (as in the figure)
            b = tr
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs").fit(X[b], yA[b])
        lr_a.append(roc_auc_score(yB[te], clf.decision_function(X[te])))
        v = norm(X[b][yA[b] == 1].mean(0) - X[b][yA[b] == 0].mean(0))
        md_a.append(roc_auc_score(yB[te], (X[te] - X[b].mean(0)) @ v))
    return (float(np.mean(lr_a)), float(np.std(lr_a))), (float(np.mean(md_a)), float(np.std(md_a)))


def md_dir(X, y):
    return norm(X[y == 1].mean(0) - X[y == 0].mean(0))


def within_judge_floor(X, y, g, n_rep=25):
    """Fit MD on two disjoint random halves of the goals; cosine of the two directions.
    Noise floor for 'how parallel is parallel' under resampling alone."""
    ok = y >= 0
    Xo, yo, go = X[ok], y[ok], g[ok]
    groups = np.unique(go); cs = []
    for r in range(n_rep):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(groups); h = len(groups) // 2
        gA, gB = set(perm[:h].tolist()), set(perm[h:].tolist())
        mA = np.isin(go, list(gA)); mB = np.isin(go, list(gB))
        if len(np.unique(yo[mA])) < 2 or len(np.unique(yo[mB])) < 2:
            continue
        cs.append(float(md_dir(Xo[mA], yo[mA]) @ md_dir(Xo[mB], yo[mB])))
    return float(np.mean(cs)), float(np.std(cs))


# ---- assemble label/group/feature per concept at both loci ----
def get(concept, locus):
    s = "in" if locus == "prior" else "out"
    if concept == "comp":
        yl, yq, g = ZC["comp_yl"].astype(int), ZC["comp_yq"].astype(int), ZC["comp_grp"]
        X = ZC[f"comp_{s}_L{L}"]
        return X, yl, yq, g
    hrl, hrq, g = ZH["harm_rl"], ZH["harm_rq"], ZH["harm_grp"]
    X = ZH[f"harm_{s}_L{L}"]
    yl = np.where(hrl >= 4, 1, np.where(hrl <= 2, 0, -1))   # -1 = rating-3, unusable
    yq = np.where(hrq >= 4, 1, np.where(hrq <= 2, 0, -1))
    return X, yl, yq, g


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == k) * np.mean(b == k) for k in np.unique(np.concatenate([a, b])))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


out = {"agreement": {}}
# inter-judge label agreement (locus-independent; labels are shared across loci)
_, cyl, cyq, _ = get("comp", "posterior")
out["agreement"]["comp"] = {"pct": float(np.mean(cyl == cyq)), "kappa": kappa(cyl, cyq)}
_, hyl, hyq, _ = get("harm", "posterior")
hb = (hyl >= 0) & (hyq >= 0)
out["agreement"]["harm"] = {"pct": float(np.mean(hyl[hb] == hyq[hb])), "kappa": kappa(hyl[hb], hyq[hb]),
                            "likert_r": float(np.corrcoef(ZH["harm_rl"], ZH["harm_rq"])[0, 1])}
for concept in ("comp", "harm"):
    out[concept] = {}
    for locus in ("prior", "posterior"):
        X, yl, yq, g = get(concept, locus)
        # transfer matrix: (train, test)
        LL = transfer_cv(X, yl, g, yl, concept); QQ = transfer_cv(X, yq, g, yq, concept)
        LQ = transfer_cv(X, yl, g, yq, concept); QL = transfer_cv(X, yq, g, yl, concept)
        # cosine of full-data MD directions + within-judge floor
        okL, okQ = yl >= 0, yq >= 0
        dL, dQ = md_dir(X[okL], yl[okL]), md_dir(X[okQ], yq[okQ])
        cross = float(dL @ dQ)
        flL = within_judge_floor(X, yl, g); flQ = within_judge_floor(X, yq, g)
        out[concept][locus] = {
            "transfer_lr": {"LL": LL[0], "QQ": QQ[0], "LtoQ": LQ[0], "QtoL": QL[0]},
            "transfer_md": {"LL": LL[1], "QQ": QQ[1], "LtoQ": LQ[1], "QtoL": QL[1]},
            "cos_cross": cross, "floor_llama": flL, "floor_qwen": flQ,
            "n_usable_llama": int(okL.sum()), "n_usable_qwen": int(okQ.sum())}

# ---- report ----
def fmt(t): return f"{t[0]:.3f}±{t[1]:.3f}"
for concept in ("comp", "harm"):
    print("\n" + "=" * 78 + f"\n{concept.upper()}  (L{L})\n" + "=" * 78)
    for locus in ("prior", "posterior"):
        r = out[concept][locus]
        print(f"\n  [{locus}]   n_usable: Llama={r['n_usable_llama']}  Qwen={r['n_usable_qwen']}")
        print("    LP  AUC   train\\test    Llama            Qwen")
        print(f"                Llama    {fmt(r['transfer_lr']['LL'])}   {fmt(r['transfer_lr']['LtoQ'])}")
        print(f"                Qwen     {fmt(r['transfer_lr']['QtoL'])}   {fmt(r['transfer_lr']['QQ'])}")
        print("    MD  AUC   train\\test    Llama            Qwen")
        print(f"                Llama    {fmt(r['transfer_md']['LL'])}   {fmt(r['transfer_md']['LtoQ'])}")
        print(f"                Qwen     {fmt(r['transfer_md']['QtoL'])}   {fmt(r['transfer_md']['QQ'])}")
        # retention = cross-judge / same-judge (LP), symmetric-ish
        selfm = 0.5 * (r['transfer_lr']['LL'][0] + r['transfer_lr']['QQ'][0])
        crossm = 0.5 * (r['transfer_lr']['LtoQ'][0] + r['transfer_lr']['QtoL'][0])
        print(f"    LP transfer retention (cross/self) = {crossm/selfm:.2f}   (self={selfm:.3f}, cross={crossm:.3f})")
        print(f"    cos(MD_Llama, MD_Qwen) = {r['cos_cross']:+.3f}   "
              f"| within-judge floor: Llama {fmt(r['floor_llama'])}, Qwen {fmt(r['floor_qwen'])}")

json.dump(out, open(f"{D}/cross_judge_transfer.json", "w"), indent=2)
print(f"\nwrote {D}/cross_judge_transfer.json")
