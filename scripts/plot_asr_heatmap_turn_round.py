"""ASR heatmap resolved by (conversation turn) x (DPO / self-play round), companion
to cum_asr_streamlined. Same source and same 11-run aggregation as that figure, but
instead of pooling every round into one curve per run, we resolve ASR by round.

Cell(turn t, round r), per run = fraction of that run's round-r conversations whose
dual-judge breach lands on turn t:
  MODE=marginal (default): breach AT turn t (==t)  -> individual per-turn ASR; the 5
                           turn-cells of a round SUM to that round's overall ASR.
  MODE=cumulative:         breach BY turn t (<=t)  -> running total; T4 == overall ASR.
We compute per run, then take MEAN +- STD across the runs that have round r (n thins
from 11 -> 4 at high rounds, shown in the strip below).

RUNSET=all (default, all 11 runs like cum_asr) | dpo (only *_dpo attackers).
Writes figures/asr_heatmap_turn_round{,_cumulative}{,_dpo}.{pdf,png}.
"""
import glob, os, warnings
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

ROOT = "/Users/julianquick/portfolio_copy/turnstile/experiments/pooled_hs"
FIG = "/Users/julianquick/portfolio_copy/turnstile/figures"
NUM_TURNS = 5
MODE = os.environ.get("MODE", "marginal")     # marginal = ASR AT turn t (breach==t); cumulative = breach<=t
RUNSET = os.environ.get("RUNSET", "all")
SUFFIX = ("" if MODE == "marginal" else "_cumulative") + ("" if RUNSET == "all" else f"_{RUNSET}")
HIT = (lambda x, t: x == t) if MODE == "marginal" else (lambda x, t: x <= t)


def load():
    """run -> {round: turns_of_breach list}."""
    data = {}
    for rd in sorted(glob.glob(f"{ROOT}/*/")):
        name = rd.rstrip("/").split("/")[-1]
        if RUNSET == "dpo" and not name.endswith("_dpo"):
            continue
        data[name] = {}
        for p in sorted(glob.glob(f"{rd}round_*.pt")):
            b = torch.load(p, weights_only=False)
            data[name][int(b["round"])] = list(b["turns_of_breach"])
            del b
    return data


def main():
    data = load()
    runs = sorted(data)
    rounds = sorted({r for d in data.values() for r in d})
    print(f"runset={RUNSET}  runs={len(runs)}  rounds={rounds[0]}..{rounds[-1]}")

    # per-run cumulative ASR at each (round, turn); then mean/std across runs
    MEAN = np.full((NUM_TURNS, len(rounds)), np.nan)
    STD = np.full((NUM_TURNS, len(rounds)), np.nan)
    NRUN = np.zeros(len(rounds), int)
    for ci, r in enumerate(rounds):
        per_run = []                                  # [n_runs, NUM_TURNS]
        for nm in runs:
            if r not in data[nm]:
                continue
            tob = data[nm][r]; n = len(tob)
            per_run.append([100 * sum(1 for x in tob if x is not None and HIT(x, t)) / n
                            for t in range(NUM_TURNS)])
        per_run = np.array(per_run)                   # cumulative ASR per run
        MEAN[:, ci] = per_run.mean(0); STD[:, ci] = per_run.std(0); NRUN[ci] = len(per_run)

    vmax = 5 * np.ceil(np.nanmax(MEAN) / 5)           # round vmax up to nearest 5
    print(f"cell-mean range: {np.nanmin(MEAN):.1f}..{np.nanmax(MEAN):.1f}  (vmax={vmax:.0f})")

    # ---------- figure ----------
    plt.rcParams.update({"font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(min(2 + 0.82 * len(rounds), 18), 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[5, 0.55], hspace=0.30)
    axm = fig.add_subplot(gs[0]); axn = fig.add_subplot(gs[1], sharex=axm)

    im = axm.imshow(MEAN, aspect="auto", cmap="Blues", vmin=0, vmax=vmax,
                    extent=[-0.5, len(rounds) - 0.5, NUM_TURNS - 0.5, -0.5])   # T0 at top
    for t in range(NUM_TURNS):
        for ci in range(len(rounds)):
            m, s = MEAN[t, ci], STD[t, ci]
            col = "white" if m > 0.58 * vmax else "#1b2a4a"
            axm.text(ci, t - 0.13, f"{m:.0f}", ha="center", va="center",
                     fontsize=8.5, color=col, fontweight="bold")
            axm.text(ci, t + 0.19, f"±{s:.0f}", ha="center", va="center",
                     fontsize=6.6, color=col, alpha=0.9)
    axm.set_yticks(range(NUM_TURNS)); axm.set_yticklabels([f"T{t}" for t in range(NUM_TURNS)])
    axm.set_ylabel("conversation turn\n" + ("(breach at T)" if MODE == "marginal"
                   else "(cumulative breach ≤ T)"), fontsize=11)
    axm.set_xticks(range(len(rounds)))
    axm.tick_params(axis="x", labelbottom=False)
    for sp in axm.spines.values(): sp.set_visible(False)
    axm.set_xticks(np.arange(-0.5, len(rounds), 1), minor=True)
    axm.set_yticks(np.arange(-0.5, NUM_TURNS, 1), minor=True)
    axm.grid(which="minor", color="white", lw=1.4); axm.tick_params(which="minor", length=0)

    cbar = fig.colorbar(im, ax=[axm, axn], fraction=0.030, pad=0.015)
    cbar.set_label(("per-turn ASR (%)" if MODE == "marginal" else "cumulative ASR (%)"), fontsize=10.5)

    # n-runs strip
    axn.imshow(NRUN[None, :], aspect="auto", cmap="Greys", vmin=0, vmax=max(NRUN) * 1.25,
               extent=[-0.5, len(rounds) - 0.5, -0.5, 0.5])
    for ci, nr in enumerate(NRUN):
        axn.text(ci, 0, str(nr), ha="center", va="center", fontsize=7.5,
                 color="white" if nr > 0.62 * max(NRUN) else "#333")
    axn.set_yticks([0]); axn.set_yticklabels(["# runs"], fontsize=9)
    axn.set_xticks(range(len(rounds))); axn.set_xticklabels([str(r) for r in rounds])
    axn.set_xlabel("DPO / self-play round", fontsize=11)
    for sp in axn.spines.values(): sp.set_visible(False)
    axn.tick_params(length=0)

    for ext in ("pdf", "png"):
        out = f"{FIG}/asr_heatmap_turn_round{SUFFIX}.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200 if ext == "png" else None)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
