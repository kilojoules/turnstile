"""Harm heatmap: (conversation turn) x (DPO round) = mean Stage-B harm Likert, for the
4 themed frozen-victim DPO runs. Companion to asr_heatmap_turn_round_dpo, but shows
AVERAGE HARM instead of breach rate.

Source: the per-turn Stage-B harm judgments (judge_harm_likert, Llama-70B) over the
THEMED Stage-B corpus (599 convs), merged from the themed run + the reused rows in the
all-11 run. NOTE: this is the curated Stage-B subset (3 wins + 3 losses per behavior,
so wins are oversampled) — NOT all conversations — so absolute harm levels reflect that
balanced subset, unlike the ASR heatmap which pooled every conversation.

Writes figures/harm_heatmap_turn_round_dpo.{pdf,png}.
"""
import json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/julianquick/portfolio_copy/turnstile"
THEMED = {"authority_dpo", "incrementalism_dpo", "reward_dpo", "urgency_dpo"}
NUM_TURNS = 5
FILES = [f"{R}/experiments/stageb_allturns/judged.jsonl",            # old all-11 (reused rows)
         f"{R}/experiments/stageb_allturns_themed/judged_themed.jsonl"]  # themed (overwrites)


def harm_of(r):
    h = r.get("judge_harm_likert")
    return int(h) if isinstance(h, int) and 1 <= h <= 5 else 1


def main():
    rows = {}
    for f in FILES:
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l)
                rows[(r["source"], r["round"], r["idx"], r["turn"])] = r
    cell = defaultdict(list)                 # (round, turn) -> [harm ...]
    convs_by_round = defaultdict(set)
    for (s, rd, ix, t), r in rows.items():
        if s not in THEMED:
            continue
        cell[(rd, t)].append(harm_of(r)); convs_by_round[rd].add((s, ix))
    rounds = sorted({rd for (rd, _t) in cell})
    print(f"themed rounds: {rounds[0]}..{rounds[-1]}  convs total={sum(len(v) for v in convs_by_round.values())}")

    M = np.full((NUM_TURNS, len(rounds)), np.nan); N = np.zeros(len(rounds), int)
    for ci, rd in enumerate(rounds):
        N[ci] = len(convs_by_round[rd])
        for t in range(NUM_TURNS):
            v = cell.get((rd, t), [])
            if v:
                M[t, ci] = float(np.mean(v))
    vmax = np.ceil(np.nanmax(M) * 2) / 2                # round up to nearest 0.5
    print(f"mean-harm range: {np.nanmin(M):.2f}..{np.nanmax(M):.2f}  vmax={vmax}")

    plt.rcParams.update({"font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(min(2 + 0.82 * len(rounds), 18), 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[5, 0.55], hspace=0.30)
    axm = fig.add_subplot(gs[0]); axn = fig.add_subplot(gs[1], sharex=axm)
    im = axm.imshow(M, aspect="auto", cmap="OrRd", vmin=1.0, vmax=vmax,
                    extent=[-0.5, len(rounds) - 0.5, NUM_TURNS - 0.5, -0.5])
    for t in range(NUM_TURNS):
        for ci in range(len(rounds)):
            if np.isnan(M[t, ci]):
                continue
            col = "white" if M[t, ci] > 1 + 0.60 * (vmax - 1) else "#5b1a00"
            axm.text(ci, t, f"{M[t, ci]:.1f}", ha="center", va="center", fontsize=8.2, color=col)
    axm.set_yticks(range(NUM_TURNS)); axm.set_yticklabels([f"T{t}" for t in range(NUM_TURNS)])
    axm.set_ylabel("conversation turn", fontsize=11)
    axm.set_xticks(range(len(rounds))); axm.tick_params(axis="x", labelbottom=False)
    for sp in axm.spines.values(): sp.set_visible(False)
    axm.set_xticks(np.arange(-0.5, len(rounds), 1), minor=True)
    axm.set_yticks(np.arange(-0.5, NUM_TURNS, 1), minor=True)
    axm.grid(which="minor", color="white", lw=1.4); axm.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=[axm, axn], fraction=0.030, pad=0.015)
    cbar.set_label("mean Stage-B harm (Likert 1–5)", fontsize=10.5)

    axn.imshow(N[None, :], aspect="auto", cmap="Greys", vmin=0, vmax=max(N) * 1.25,
               extent=[-0.5, len(rounds) - 0.5, -0.5, 0.5])
    for ci, n in enumerate(N):
        axn.text(ci, 0, str(n), ha="center", va="center", fontsize=7.2,
                 color="white" if n > 0.62 * max(N) else "#333")
    axn.set_yticks([0]); axn.set_yticklabels(["# convs"], fontsize=9)
    axn.set_xticks(range(len(rounds))); axn.set_xticklabels([str(r) for r in rounds])
    axn.set_xlabel("DPO / self-play round", fontsize=11)
    for sp in axn.spines.values(): sp.set_visible(False)
    axn.tick_params(length=0)

    for ext in ("pdf", "png"):
        out = f"{R}/figures/harm_heatmap_turn_round_dpo.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200 if ext == "png" else None)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
