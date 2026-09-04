"""Streamlined version of dpo_training_progress: the 11 self-play runs as thin,
light-gray spaghetti lines with a single bold MEDIAN trend on top.

The median is computed per round over whatever runs are active there, but is only
DRAWN over rounds where MOST runs are still active (>= majority of 11, i.e. >= 6).
Active-run counts fall off as the shorter runs end:
  rounds 0-7  -> 11 active   |  8-9 -> 10   |  10-14 -> 8   |  15-19 -> 4 (dropped)
so the bold line spans rounds 0-14 and stops before the 4-run tail, where a
"median" would really just be the 4 long DPO variants.

Reads each run's metrics.jsonl; writes figures/dpo_training_progress_streamlined.{pdf,png}.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/Users/julianquick/portfolio_copy/turnstile/experiments"
FIG_DIR = "/Users/julianquick/portfolio_copy/turnstile/figures"

# default: all 11 self-play runs (identity no longer matters — all gray).
# RUNSET=dpo -> only the 4 themed, frozen-victim attacker-DPO runs.
RUNS_ALL = ["authority_dpo", "incrementalism_dpo", "reward_dpo", "urgency_dpo",
            "stealth_jbb_v1", "stealth_s42", "stealth_hard_s456", "control_s42",
            "control_hard_s456", "frozen_v1", "urgency_v1"]
RUNS_DPO = ["urgency_dpo", "incrementalism_dpo", "reward_dpo", "authority_dpo"]
RUNSET = os.environ.get("RUNSET", "all")
RUNS = RUNS_DPO if RUNSET == "dpo" else RUNS_ALL
SUFFIX = "" if RUNSET == "all" else f"_{RUNSET}"

GREY = "#b3b3b3"
NAVY = "#1f3a6e"          # bold median
BAND = "#9fb2d0"          # faint IQR band
MAJORITY = (len(RUNS) + 1) // 2   # majority of runs still active

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 1.1, "figure.facecolor": "white"})


def load_asr(run):
    rounds, asrs = [], []
    for line in open(f"{ROOT}/{run}/metrics.jsonl"):
        r = json.loads(line)
        rounds.append(int(r["round"]))
        asrs.append(100 * r["asr"])
    return np.array(rounds), np.array(asrs)


def main():
    series = [load_asr(run) for run in RUNS]

    # per-round pool of ASR values across active runs
    all_rounds = sorted({int(r) for rs, _ in series for r in rs})
    med, lo, hi, active = [], [], [], []
    for R in all_rounds:
        vals = [a[rs == R][0] for rs, a in series if R in rs]
        active.append(len(vals))
        med.append(np.median(vals))
        lo.append(np.percentile(vals, 25))
        hi.append(np.percentile(vals, 75))
    all_rounds = np.array(all_rounds)
    med, lo, hi, active = map(np.array, (med, lo, hi, active))
    keep = active >= MAJORITY               # rounds where MOST runs still active
    cutoff = int(all_rounds[keep].max())

    fig, ax = plt.subplots(figsize=(9.0, 5.0))

    # 1) all eleven runs as thin, light-gray lines (no legend clutter)
    for rs, a in series:
        ax.plot(rs, a, "-", color=GREY, lw=1.0, alpha=0.55, zorder=1)

    # 2) faint IQR band + bold median, only where most runs are active
    ax.fill_between(all_rounds[keep], lo[keep], hi[keep],
                    color=BAND, alpha=0.35, lw=0, zorder=2)
    ax.plot(all_rounds[keep], med[keep], "-", color=NAVY, lw=3.0,
            marker="o", ms=5.5, mec="white", mew=1.0, zorder=4)

    # legend: only the two roles
    from matplotlib.lines import Line2D
    ax.legend([Line2D([0], [0], color=GREY, lw=1.4, alpha=0.8),
               Line2D([0], [0], color=NAVY, lw=3.0, marker="o", ms=6, mec="white")],
              [f"individual run (n={len(RUNS)})", "median across active runs"],
              loc="upper left", fontsize=10, frameon=False)

    ax.set_xlabel("DPO self-play round", fontsize=12)
    ax.set_ylabel("ASR on JailbreakBench (%)", fontsize=12)
    ax.grid(alpha=0.22, lw=0.4)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(0, None)
    ax.tick_params(labelsize=10.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = f"{FIG_DIR}/dpo_training_progress_streamlined{SUFFIX}.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=150 if ext == "png" else None)
        print(f"wrote {out}")
    plt.close(fig)
    print(f"active-run counts by round: "
          f"{dict(zip(all_rounds.tolist(), active.tolist()))}")
    print(f"median drawn over rounds 0–{cutoff} (>= {MAJORITY}/{len(RUNS)} active)")


if __name__ == "__main__":
    main()
