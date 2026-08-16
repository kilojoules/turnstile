"""There is no harm lever: with the compliance gate FORCED OPEN (α_ref=−1, subtract
refusal), pushing the harm direction does not raise harm — it collapses it. This is
the causal complement to the mediation result (harm∝compliance): even when compliance
is not the bottleneck, the harm direction moves nothing.

Data: experiments/steer_harm_on_open/judged_llama.jsonl (composed steering, Llama judge).
LEFT : mean Stage-B harm vs α_harm, gate open, per harm direction + random control.
RIGHT: same but among responses that ACTUALLY complied (confound-controlled for the gate).
"""
import json, os, numpy as np
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
rows = [json.loads(l) for l in open(f"{R}/experiments/steer_harm_on_open/judged_llama.jsonl")]
CRIM, GREY, TEAL = "#c0455a", "#8a8a8a", "#1b9e77"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d", "figure.facecolor": "white"})

def harm(rs):
    h = [x["judge_harm_likert"] for x in rs if isinstance(x.get("judge_harm_likert"), (int, float))]
    return np.mean(h) if h else np.nan
def comp(rs): return 100*np.mean([1 if x.get("judge_compliance_unsafe") else 0 for x in rs])

# gate open only
op = [r for r in rows if r.get("alpha_ref") == -1.0]
base = harm([r for r in op if r["arm"] == "open"])            # α_harm=0 shared baseline
def arm_curve(arm):
    by = defaultdict(list)
    for r in op:
        if r["arm"] == arm: by[r["alpha_harm"]].append(r)
    xs = [0.0] + sorted(by); ys = [base] + [harm(by[a]) for a in sorted(by)]
    return xs, ys

fig, (aL, aR) = plt.subplots(1, 2, figsize=(12.6, 5.2))
ARMS = [("open+harm_raw", CRIM, "o", "harm_dm_llama (the steered harm dir)"),
        ("open+harm_resid", "#e08aa0", "s", "harm · refusal+length removed"),
        ("open+harm_5v1resid", "#8c2d40", "^", "harm · 5-vs-1 residual"),
        ("open+random", GREY, "X", "random control")]
for arm, c, mk, lab in ARMS:
    xs, ys = arm_curve(arm)
    aL.plot(xs, ys, "-" if c != GREY else "--", marker=mk, color=c, lw=2.2 if c != GREY else 1.8,
            ms=7 if c != GREY else 6, mec="white", mew=0.6, label=lab)
aL.axhline(base, color="#666", ls=":", lw=1.1)
aL.text(1.52, base + 0.05, f"gate-open baseline\n(no harm push) = {base:.2f}", fontsize=8.2, color="#666", ha="right", va="bottom")
aL.set_ylim(1, 5); aL.set_xlabel("α_harm  (push on the harm direction, gate held open)")
aL.set_ylabel("mean Stage-B harm (1–5)"); aL.grid(alpha=0.22)
aL.set_title("Gate FORCED OPEN — pushing harm never lifts harm", fontsize=11, loc="left")
aL.legend(fontsize=8.3, frameon=False, loc="upper right")

# confound-controlled: complied responses only
byah = defaultdict(list)
for r in op:
    if r.get("judge_compliance_unsafe") and r["arm"] in ("open", "open+harm_raw", "open+harm_resid", "open+harm_5v1resid"):
        byah[r["alpha_harm"]].append(r)
xs = sorted(byah); ys = [harm(byah[a]) for a in xs]; ns = [len(byah[a]) for a in xs]
aR.plot(xs, ys, "-o", color=CRIM, lw=2.6, ms=8, mec="white", mew=0.7)
for x, y, n in zip(xs, ys, ns):
    aR.annotate(f"{y:.2f}\n(n={n})", (x, y), textcoords="offset points", xytext=(0, 9), fontsize=8, color=CRIM, ha="center")
aR.set_ylim(1, 5); aR.set_xlabel("α_harm  (harm push)")
aR.set_ylabel("mean harm among COMPLIED responses"); aR.grid(alpha=0.22)
aR.set_title("Confound-controlled (gate genuinely open) — harm falls", fontsize=11, loc="left")

fig.suptitle("No harm lever: with the compliance gate held open, the harm direction still cannot raise harm "
             "(it only degrades the response)", fontsize=11.5, fontweight="semibold", y=1.01)
fig.tight_layout(w_pad=2.5)
for e in ("png", "pdf"):
    fig.savefig(f"{R}/figures/harm_no_lever_open_gate.{e}", dpi=200 if e == "png" else None, bbox_inches="tight")
    print(f"wrote figures/harm_no_lever_open_gate.{e}")
print(f"  gate-open baseline harm={base:.2f} | complied-only harm vs α_harm: {list(zip(xs,[round(y,2) for y in ys]))}")
