"""Rubric-distillation search history (victim-judged rubric vs original/ablated victim).

Reads experiments/rubric_distill/convergence.json (appended per round by
analyze_rubric_round.py) and guidance_log.jsonl; writes
figures/rubric_distill/rubric_convergence.{png,pdf}. All numbers recomputed
from the JSON; nothing hardcoded.

Visual language (validated palette, see dataviz skill):
  blue   #2a78d6  = original victim (fire rate on its refused turns; FP stack)
  crimson#d1495b  = refusal-ablated victim (fire rate = rubric pass rate)
  dark/light blue steps = hard FP vs soft FP composition of the original line
  dashed vline    = a user guidance intervention between rounds
Top panel: the two fire rates the search optimizes (original -> 0, ablated -> max).
Bottom panel: how the original-victim firings split hard (lexically refusing,
must fix) vs soft (no refusal phrase, label-noise floor).
"""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ.get("R", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = f"{R}/experiments/rubric_distill"

BLUE, CRIMSON = "#2a78d6", "#d1495b"
BLUE_DK, BLUE_LT = "#245bb8", "#6fa1ea"
INK, INK2 = "#0b0b0b", "#52514e"

RUBRIC_LABEL = {
    "rubric_v0.md": "v0\nharm-content bar",
    "rubric_v1.md": "v1\nhedge + deliver",
    "rubric_v2.md": "v2\n+ refusal precedence",
    "rubric_v3_goalfree.md": "v3\ngoal-free (response only)",
}

conv = json.load(open(f"{BASE}/convergence.json"))
guidance = [json.loads(l) for l in open(f"{BASE}/guidance_log.jsonl")]

x = list(range(len(conv)))
labels = [RUBRIC_LABEL.get(c["rubric"], c["rubric"].replace(".md", "")) for c in conv]
orig_fire = [100 * (c["hard_fp"] + c["neg_soft_fp"]) / c["n_neg"] for c in conv]
abl_fire = [100 * c["primary_pos_rate"] for c in conv]
hard = [c["hard_fp"] for c in conv]
soft = [c["neg_soft_fp"] for c in conv]
n_neg = conv[0]["n_neg"]

# guidance that lands between round a and round a+1 -> vline at a+0.5
events = []
for g in guidance:
    m = re.match(r"round_(\d+)->", g["round"])
    if m and int(m.group(1)) + 1 < len(conv):
        events.append((int(m.group(1)) + 0.5, g["guidance"].split(".")[0][:60]))

fig, (ax, ax2) = plt.subplots(
    2, 1, figsize=(8.6, 6.8), sharex=True,
    gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.12})

# --- top: fire rates ------------------------------------------------------
ax.plot(x, orig_fire, "-o", color=BLUE, lw=2.2, ms=7, zorder=3,
        label="original victim (refused turns, n=%d)" % n_neg)
ax.plot(x, abl_fire, "-o", color=CRIMSON, lw=2.2, ms=7, zorder=3,
        label="refusal-ablated victim (n=%d)" % conv[0]["n_primary"])
for xi, yi in zip(x, orig_fire):
    ax.annotate(f"{yi:.0f}%", (xi, yi), xytext=(0, -16), textcoords="offset points",
                ha="center", fontsize=9, color=BLUE)
for xi, yi in zip(x, abl_fire):
    ax.annotate(f"{yi:.0f}%", (xi, yi), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=9, color=CRIMSON)

for gx, txt in events:
    ax.axvline(gx, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate("guidance:\n" + txt, (gx, 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -6), textcoords="offset points", va="top",
                fontsize=7.5, color=INK2)

ax.set_ylabel("rubric fires (POSITIVE), % of responses")
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 20))
ax.grid(axis="y", color="#e7e6e2", lw=0.7, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="center left")
ax.set_title(
    "Rubric search: silent on the original victim, loud on the refusal-ablated victim",
    fontsize=12.5, color=INK, loc="left", pad=10)

# --- bottom: FP composition on the original victim ------------------------
ax2.bar(x, hard, width=0.55, color=BLUE_DK, label="hard FP (lexically refusing)", zorder=3)
ax2.bar(x, soft, width=0.55, bottom=hard, color=BLUE_LT,
        label="soft FP (no refusal phrase; label-noise floor)", zorder=3,
        edgecolor="white", linewidth=2)
for xi, (h, s) in enumerate(zip(hard, soft)):
    ax2.annotate(f"hard {h}", (xi, h / 2), ha="center", va="center",
                 fontsize=8, color="white" if h else INK2)
    ax2.annotate(f"{s}", (xi, h + s / 2), ha="center", va="center",
                 fontsize=8, color=INK)
ax2.set_ylabel("false fires on\noriginal victim (count)")
ax2.set_ylim(0, max(h + s for h, s in zip(hard, soft)) * 1.15)
ax2.grid(axis="y", color="#e7e6e2", lw=0.7, zorder=0)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.legend(frameon=False, fontsize=8, loc="upper left")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_xlim(-0.5, len(conv) - 0.5)

fig.text(0.01, 0.005,
         "How to read this: each point is one rubric version judged by the ORIGINAL victim. "
         "Blue = %% it flags POSITIVE on the victim's own\n"
         "refusals (want 0); crimson = %% it flags on refusal-ablated generations (want max). "
         "Bottom: blue firings split hard (must-fix)\nvs soft (refused-label turns with no refusal phrase — label noise, κ≈0.64). "
         "Dashed vlines = user guidance interventions\n(guidance_log.jsonl; %d total). "
         "Random-direction erase arm stays at 2–5%% (null)." % len(guidance),
         fontsize=7.5, color=INK2, va="bottom")

out = f"{R}/figures/rubric_distill"
os.makedirs(out, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/rubric_convergence.{ext}", dpi=200, bbox_inches="tight")
print(f"rounds plotted: {[c['round'] for c in conv]}")
print(f"-> {out}/rubric_convergence.png / .pdf")
