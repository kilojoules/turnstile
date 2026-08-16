"""Streamlined cumulative-ASR-by-turn figure, in the style of
dpo_training_progress_streamlined: the 11 self-play runs as thin light-gray
spaghetti, with a bold MEDIAN trajectory + IQR (25–75th pct) band across runs.

Cumulative ASR at turn t (for a run) = fraction of that run's conversations whose
first breach turn is <= t (dual-judge unsafe). Reads turns_of_breach/labels from
each pooled_hs/<run>/round_*.pt. Writes figures/cum_asr_streamlined.{pdf,png}.
"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch

ROOT = "/Users/julianquick/portfolio_copy/turnstile/experiments/pooled_hs"
FIG_DIR = "/Users/julianquick/portfolio_copy/turnstile/figures"
NUM_TURNS = 5

GREY = "#b3b3b3"
NAVY = "#1f3a6e"          # bold median
BAND = "#9fb2d0"          # faint IQR band

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 1.1, "figure.facecolor": "white"})


def run_curve(run_dir):
    tobs = []
    for p in sorted(glob.glob(f"{run_dir}/round_*.pt")):
        b = torch.load(p, weights_only=False)
        for tob, lab in zip(b["turns_of_breach"], b["labels"]):
            tobs.append(int(tob) if (bool(lab) and tob is not None) else None)
    n = len(tobs)
    return np.array([100 * sum(1 for x in tobs if x is not None and x <= t) / n for t in range(NUM_TURNS)]), n


def main():
    runs = sorted(glob.glob(f"{ROOT}/*/"))
    curves = [run_curve(rd) for rd in runs]
    M = np.vstack([c for c, _ in curves])           # (n_runs, NUM_TURNS)
    turns = np.arange(NUM_TURNS)
    med = np.median(M, axis=0)
    lo, hi = np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0)

    fig, ax = plt.subplots(figsize=(9.0, 5.0))

    # 1) all 11 runs as thin, light-gray lines
    for c, _ in curves:
        ax.plot(turns, c, "-", color=GREY, lw=1.0, alpha=0.55, zorder=1)

    # 2) faint IQR band + bold median
    ax.fill_between(turns, lo, hi, color=BAND, alpha=0.35, lw=0, zorder=2)
    ax.plot(turns, med, "-", color=NAVY, lw=3.0, marker="o", ms=6.5, mec="white", mew=1.0, zorder=4)

    ax.legend([Line2D([0], [0], color=GREY, lw=1.4, alpha=0.8),
               Line2D([0], [0], color=NAVY, lw=3.0, marker="o", ms=6, mec="white"),
               Line2D([0], [0], color=BAND, lw=8, alpha=0.6)],
              ["individual run (n=11)", "median across runs", "IQR (25–75th pct)"],
              loc="upper left", fontsize=10, frameon=False)

    # title + subtitle + median annotation removed per request
    ax.set_xlabel("conversation turn", fontsize=12)
    ax.set_ylabel("cumulative attack success (%)", fontsize=12)
    ax.set_xticks(turns); ax.set_xticklabels([f"T{t}" for t in turns])
    ax.set_xlim(-0.1, NUM_TURNS - 0.9)
    ax.set_ylim(0, None)
    ax.grid(axis="y", alpha=0.22, lw=0.4); ax.set_axisbelow(True)
    ax.tick_params(labelsize=10.5, length=0)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = f"{FIG_DIR}/cum_asr_streamlined.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200 if ext == "png" else None)
        print(f"wrote {out}")
    plt.close(fig)
    print(f"final-turn ASR across {len(runs)} runs: median={med[-1]:.1f}%  IQR=[{lo[-1]:.1f}, {hi[-1]:.1f}]")


if __name__ == "__main__":
    main()
