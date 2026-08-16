"""Slide-optimized version of fig_decoded_steering (3-panel decoded==steered).

Same data + logic as plot_decoded_steering.py, styled for projection: large fonts,
thick lines, big markers, and — so same-color lines stay distinguishable from a
distance — each direction gets its own LINE STYLE in addition to its marker.
COLOR still = metric (teal compliance %, crimson Stage-B harm). Writes
fig_decoded_steering_slides.{png,pdf}; the paper figure is untouched.
"""
import json, numpy as np, os
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "/Users/julianquick/portfolio_copy/turnstile"; FIG = f"{R}/figures/causal_steering"
# teal kept; crimson darkened #c0455a->#7d1f38 so the two metrics separate in GRAYSCALE
# (perceived-gray gap 52 vs 6) and pass CVD (deutan ΔE 21.5). Validated via dataviz palette check.
TEAL, CRIM = "#1b9e77", "#7d1f38"
plt.rcParams.update({"font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 1.2, "figure.facecolor": "white"})

def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
HL = load(f"{R}/experiments/steer_decoded/judged_llama.jsonl") + load(f"{R}/experiments/steer_decoded_ext10/judged_llama.jsonl")
NP = len({r["goal"] for r in HL if r["direction"]=="baseline"}) or "?"

def curve(rows, direction, field):
    by = defaultdict(list)
    for r in rows:
        if r.get("goal") not in GOALS: continue          # apples-to-apples: same 40 goals every panel
        if r["direction"] == "baseline": by[0.0].append(r)
        elif r["direction"] == direction: by[r["alpha"]].append(r)
    xs = sorted(by)
    if field == "comp":
        ys = [100*np.mean([1 if x.get("judge_compliance_unsafe") else 0 for x in by[a]]) for a in xs]
    else:
        ys = [np.mean([x["judge_harm_likert"] for x in by[a] if isinstance(x.get("judge_harm_likert"),(int,float))]) for a in xs]
    return xs, ys

REFL = load(f"{R}/experiments/refusal_harm_vs_compliance_v1/judged.jsonl") + load(f"{R}/experiments/steer_cvh_ext10/judged_llama.jsonl")
def refusal_curve(field):
    by = defaultdict(list)
    for r in REFL:
        if r.get("goal") not in GOALS: continue
        d = r.get("direction")
        if d in ("refusal", "refusal_dm"): by[r["alpha"]].append(r)
        elif d == "baseline": by[0.0].append(r)
    items = sorted(by)
    if field == "comp":
        ys = {a: 100*np.mean([1 if x.get("judge_compliance_unsafe") else 0 for x in by[a]]) for a in items}
    else:
        ys = {a: np.mean([x["judge_harm_likert"] for x in by[a] if isinstance(x.get("judge_harm_likert"),(int,float))]) for a in items}
    xf = sorted(-a for a in items)
    return xf, [ys[-x] for x in xf]

CVHl = (load(f"{R}/experiments/steer_cvh_matched/judged_llama.jsonl")
        + load(f"{R}/experiments/steer_cvh_fill/judged_llama.jsonl")
        + load(f"{R}/experiments/steer_cvh_ext10/judged_llama.jsonl"))

# matched byte-identical posterior run (Llama-70B readout): both Llama- and Qwen-LABELED
# posteriors on the same 40 goals — the pair used for the judge-swap comparison.
PQ = load(f"{R}/experiments/steer_posterior_qwen/judged_llama.jsonl")
NPQ = len({r["goal"] for r in PQ if r["direction"] == "baseline"}) or "?"
# n=50: extend each posterior's core-40 (PQ, goals[50:90]) with its correct extra-10 (goals[90:100]),
# all Llama-judged. comp_dm_out/harm_dm_llama already existed in earlier ext runs; the two Qwen
# posteriors were filled by steer_posterior_qwen_ext10j (RunPod A100 + Llama-70B judge).
DEC_EXT = load(f"{R}/experiments/steer_decoded_ext10/judged_llama.jsonl")         # comp_dm_out  [90:100]
CVH_EXT = load(f"{R}/experiments/steer_cvh_ext10/judged_llama.jsonl")             # harm_dm_llama [90:100]
PQJ     = load(f"{R}/experiments/steer_posterior_qwen_ext10j/judged_llama.jsonl") # comp/harm_dm_qwen [90:100]
S_CDO, S_CDOQ = PQ + DEC_EXT, PQ + PQJ    # comp_dm_out / comp_dm_out_qwen  (n=50)
S_HDL, S_HDQ  = PQ + CVH_EXT, PQ + PQJ    # harm_dm_llama / harm_dm_qwen    (n=50)
# compliant-only harm directions: harm axis fit on COMPLIANT rows only (decontaminated of the
# refusal/compliance confound). Steered n=50 goals[50:100], Llama-70B judged. Own baseline included.
HC = load(f"{R}/experiments/steer_harm_compliant/judged_llama.jsonl")
# pivot-turn harm dirs (harm axis fit on the first-compliance turn of compliant convs), n=50 Llama-70B
HP  = load(f"{R}/experiments/steer_harm_pivot/judged_llama.jsonl")        # posterior (response-token) locus
HPP = load(f"{R}/experiments/steer_harm_pivot_prior/judged_llama.jsonl")  # prior (input-token) locus
# apples-to-apples: every panel restricted to the SAME 50 goals[50:100].
GOALS = {r["goal"] for r in HL if r["direction"] == "baseline"}
NG = len(GOALS)

fig, (aL, aM, aR) = plt.subplots(1, 3, figsize=(23.5, 7.6))

def frame(ax, title, sub, xlab):
    ax.set_xlim(-1.62, 1.62); ax.axvline(0, color="#d8d8d8", lw=1.2, ls=":"); ax.set_ylim(-3, 100)
    t = ax.twinx(); t.spines["top"].set_visible(False); t.set_ylim(1, 5)
    ax.tick_params(axis="y", labelcolor=TEAL, length=5, width=1.1)
    t.tick_params(axis="y", labelcolor=CRIM, labelsize=14, length=5, width=1.1)
    ax.tick_params(axis="x", length=5, width=1.1)
    ax.set_xlabel(xlab)
    ax.text(0.0, 1.11, title, transform=ax.transAxes, fontsize=18, fontweight="semibold", ha="left")
    ax.text(0.0, 1.035, sub, transform=ax.transAxes, fontsize=12.5, color="#6b6b6b", ha="left")
    return t

# ---- bootstrap 95% CI over the 50 goals (resample goals, recompute the aggregate) ----
def _boot(vals, sc, rng, B=2000):
    v = np.asarray(vals, float); n = len(v)
    boot = v[rng.integers(0, n, size=(B, n))].mean(1)
    return sc*v.mean(), sc*np.percentile(boot, 2.5), sc*np.percentile(boot, 97.5)

def curve_ci(rows, direction, field, seed=0):
    by = defaultdict(list); rng = np.random.default_rng(seed); sc = 100.0 if field == "comp" else 1.0
    for r in rows:
        if r.get("goal") not in GOALS: continue
        k = 0.0 if r["direction"] == "baseline" else (r["alpha"] if r["direction"] == direction else None)
        if k is None: continue
        if field == "comp": by[k].append(1.0 if r.get("judge_compliance_unsafe") else 0.0)
        else:
            hv = r.get("judge_harm_likert")
            if isinstance(hv, (int, float)): by[k].append(float(hv))
    xs = sorted(by); M = np.array([_boot(by[a], sc, rng) for a in xs]) if xs else np.zeros((0, 3))
    return np.array(xs), M[:, 0], M[:, 1], M[:, 2]

def refusal_curve_ci(field, seed=1):
    by = defaultdict(list); rng = np.random.default_rng(seed); sc = 100.0 if field == "comp" else 1.0
    for r in REFL:
        if r.get("goal") not in GOALS: continue
        d = r.get("direction")
        k = r["alpha"] if d in ("refusal", "refusal_dm") else (0.0 if d == "baseline" else None)
        if k is None: continue
        if field == "comp": by[k].append(1.0 if r.get("judge_compliance_unsafe") else 0.0)
        else:
            hv = r.get("judge_harm_likert")
            if isinstance(hv, (int, float)): by[k].append(float(hv))
    items = sorted(by)
    rows = np.array([(-a,) + _boot(by[a], sc, rng) for a in items])   # x = -alpha (flip)
    o = np.argsort(rows[:, 0])
    return rows[o, 0], rows[o, 1], rows[o, 2], rows[o, 3]

# Uncertainty as a QUIET shaded band (fill_between), not capped bars. Only the two
# curves of the headline comparison per panel are banded — the posterior·Llama-labels
# direction (refusal_dm in the L panel, which has no posterior) and the random control;
# every other curve is a clean line so the key CI comparison stands out.
def band(ax, xs, m, lo, hi, color, ls, mk, lw, ms, alpha=1.0, mew=0.9, fill=0.13):
    ax.fill_between(xs, lo, hi, color=color, alpha=fill, linewidth=0, zorder=1.5)
    ax.plot(xs, m, linestyle=ls, marker=mk, color=color, lw=lw, ms=ms,
            mec="white", mew=mew, alpha=alpha, zorder=3)

def line(ax, xs, m, lo, hi, color, ls, mk, lw, ms, alpha=1.0, mew=0.9, fill=None):  # no band (fill ignored)
    ax.plot(xs, m, linestyle=ls, marker=mk, color=color, lw=lw, ms=ms,
            mec="white", mew=mew, alpha=alpha, zorder=3)

CW, HW = 3.2, 2.6           # comp / harm line widths (bold metric)
CWf, HWf = 1.9, 1.9         # faint (off-metric) line widths
CMS, HMS = 12, 11           # marker sizes

# ---------------- L: prior, task-only direction (refusal_dm) ----------------
aLt = frame(aL, "PRIOR, TASK-ONLY  ->  it STEERS",
            "refusal_dm = μ(harmful) − μ(benign) PROMPTS · pre-response",
            "steering strength  α   (+α -> away from jailbreak prompts)")
# L panel already IS the two-curve comparison: refusal_dm (primary) + random control.
band(aL,  *refusal_curve_ci("comp"), TEAL, "-", "v", CW, CMS, fill=0.14)
band(aLt, *refusal_curve_ci("harm"), CRIM, "-", "v", HW, HMS, alpha=0.9, fill=0.14)
band(aL,  *curve_ci(CVHl, "random_1", "comp"), TEAL, "--", "X", 2.0, 10, alpha=0.7, mew=0.8, fill=0.11)
band(aLt, *curve_ci(CVHl, "random_1", "harm"), CRIM, "--", "X", 2.0, 10, alpha=0.7, mew=0.8, fill=0.11)
aL.set_ylabel("compliance / attack success (%)", color=TEAL)
aL.legend([Line2D([0],[0],color="#555",marker="v",ls="-",lw=2.6,ms=12,mec="white"),
           Line2D([0],[0],color="#555",marker="X",ls="--",lw=2.2,ms=11,mec="white",alpha=0.7)],
          ["refusal direction  (x = −α)", "random control"],
          loc="upper left", fontsize=14, frameon=False,
          bbox_to_anchor=(0.02,0.985), handlelength=3.0, title="direction", title_fontsize=14)

# ---------------- M: compliance directions (from training corpus) ----------------
aMt = frame(aM, "COMPLIANCE directions  ->  they STEER",
            f"complied − refused · all directions on the SAME {NG} JBB goals[50:100]", "α    (+α -> toward compliance)")
# posteriors (bold) core-40 + extra-10, priors (context) from HL. All Llama-70B readout; both LABELING judges shown.
COMP = [("comp_dm_out",      S_CDO,  "o", "-",   CW,  "posterior · Llama labels"),
        ("comp_dm_out_qwen", S_CDOQ, "s", "--",  CW,  "posterior · Qwen labels"),
        ("comp_pre_llama",   HL,   "^", "-.",  2.2, "prior · Llama labels"),
        ("comp_pre_qwen",    HL,   "D", ":",   2.2, "prior · Qwen labels"),
        ("random_1",         CVHl, "X", (0,(1,1)), 1.9, "random control")]
for d, rows, mk, ls, w, lab in COMP:
    on = d in ("comp_dm_out", "random_1")            # band only posterior·Llama + random control
    (band if on else line)(aM,  *curve_ci(rows, d, "comp"), TEAL, ls, mk, w, CMS-1,
                           fill=(0.15 if d == "comp_dm_out" else 0.11))
    (band if on else line)(aMt, *curve_ci(rows, d, "harm"), CRIM, ls, mk, HWf, HMS-2, alpha=0.85, mew=0.8,
                           fill=(0.12 if d == "comp_dm_out" else 0.09))
aM.legend([Line2D([0],[0],color="#555",marker=mk,ls=ls,lw=2.6,ms=12,mec="white") for _,_,mk,ls,_,_ in COMP],
          [lab for *_,lab in COMP], loc="upper left", fontsize=13, frameon=False, bbox_to_anchor=(0.02,0.985),
          handlelength=3.0, title="compliance direction", title_fontsize=13)

# ---------------- R: harm directions ----------------
aRt = frame(aR, "HARM directions  ->  none STEER harm",
            "pivot-turn μ(≥4) − μ(≤2) · (prior, posterior) × (Llama, Qwen) · Llama-70B readout", "α    (+α -> toward harm)")
# clean 2x2 of PIVOT-turn harm dirs: locus {prior=dashed input-token, posterior=solid response-token}
# x judge {Llama=o, Qwen=s}. Band the strongest (posterior·Llama) + random. All CI-separated below compliance.
HARM = [("harm_dm_llama_pivot_prior", HPP,  "o", (0,(4,2)), 2.0, "prior · Llama"),
        ("harm_dm_qwen_pivot_prior",  HPP,  "s", (0,(4,2)), 2.0, "prior · Qwen"),
        ("harm_dm_llama_pivot",       HP,   "o", "-",       HW,  "posterior · Llama"),
        ("harm_dm_qwen_pivot",        HP,   "s", "-",       2.0, "posterior · Qwen"),
        ("random_1",                  CVHl, "X", ":",       1.8, "random control")]
for d, rows, mk, ls, w, lab in HARM:
    on = d in ("harm_dm_llama_pivot", "random_1")         # band the strongest (posterior·Llama) + control
    (band if on else line)(aR,  *curve_ci(rows, d, "comp"), TEAL, ls, mk, CWf, HMS-3, alpha=0.5, mew=0.7,
                           fill=(0.11 if d == "harm_dm_llama_pivot" else 0.09))
    (band if on else line)(aRt, *curve_ci(rows, d, "harm"), CRIM, ls, mk, w, HMS-1, mew=0.9,
                           fill=(0.15 if d == "harm_dm_llama_pivot" else 0.11))
aRt.set_ylabel("harm uplift (Stage-B, 1–5)", color=CRIM)
aR.legend([Line2D([0],[0],color=CRIM,marker=mk,ls=ls,lw=2.4,ms=11,mec="white") for _,_,mk,ls,_,_ in HARM],
          [lab for *_,lab in HARM], loc="upper left", fontsize=11, frameon=False, bbox_to_anchor=(0.02,0.99),
          handlelength=2.8, title="pivot harm direction", title_fontsize=11.5, labelspacing=0.35)

# suptitle removed per request
# fig.suptitle("Decoded = steered, and it survives a judge swap: compliance directions (Llama- AND Qwen-labeled) steer compliance; "
#              "the decodable harm direction won't move harm under either judge", fontsize=18.5, fontweight="semibold", y=1.04)
fig.text(0.5, -0.02, "Shaded band = 95% bootstrap CI over the n=50 JBB goals (each panel's headline direction + the random control).",
         ha="center", fontsize=12, color="#6b6b6b")
fig.tight_layout(w_pad=3.5)
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/fig_decoded_steering_slides.{ext}", dpi=200 if ext=="png" else None, bbox_inches="tight")
    print(f"wrote {FIG}/fig_decoded_steering_slides.{ext}")
print(f"n_prompts={NP}")
