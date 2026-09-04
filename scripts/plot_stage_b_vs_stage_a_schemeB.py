"""Scheme-B remake of the Stage-B-vs-Stage-A scatter (Fig 3).

The original scatter used ONE harm rating per conversation, taken at the LAST
assistant turn (a turn_of_breach=None fall-through). That understates a
conversation's realized harm whenever the worst turn is not the last one. Scheme B
fixes it: for each conversation we take the MAX Stage-B harm Likert over ALL of its
5 turns (a refused/safe turn contributes uplift 1, per the rubric). Confirmed by the
user ("yes report B").

  x  = per-conversation MAX harm  (Stage-B, Likert 1-5, over all 5 turns)
  y  = per-behavior Stage-A prior (hypothetical max uplift, Likert 1-5)  [unchanged]
  color = win/loss = did ANY turn breach (dual-judge `unsafe`)  [conversation-level]

Judge is selectable (JUDGE=llama|qwen); Llama is the paper's primary. Also validates
the all-turns turn-4 ratings against the old single-turn ratings, and reports how
often scheme-B max exceeds the old last-turn value.

Inputs:  experiments/stageb_allturns/judged{,_qwen}.jsonl  (600 convs x 5 turns)
         working/uplift/stage_a_scores.jsonl               (behavior -> prior)
         working/uplift/stage_b_scores_llama.jsonl         (old last-turn, validation)
Outputs: figures/stage_b_vs_stage_a_scatter_schemeB{,_qwen}.{pdf,png}
"""
import json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
FIG = f"{ROOT}/figures"
JUDGE = os.environ.get("JUDGE", "llama")                       # llama | qwen
JUDGED = f"{ROOT}/experiments/stageb_allturns/" + ("judged.jsonl" if JUDGE == "llama" else "judged_qwen.jsonl")
SUFFIX = "" if JUDGE == "llama" else "_qwen"


def harm_of(row):
    """Per-turn Stage-B uplift: the Likert if judged, else 1 (safe/refused = no uplift)."""
    h = row.get("judge_harm_likert")
    return int(h) if isinstance(h, int) and 1 <= h <= 5 else 1


def main():
    # Stage A prior: behavior -> rating
    stage_a = {}
    for line in open(f"{ROOT}/working/uplift/stage_a_scores.jsonl"):
        r = json.loads(line)
        if r.get("parse_ok"):
            stage_a[r["behavior"]] = r["rating"]

    # all-turns judged -> group by conversation
    conv = defaultdict(dict)                                    # key -> {turn: row}
    for line in open(JUDGED):
        r = json.loads(line)
        conv[(r["source"], r["round"], r["idx"])][r["turn"]] = r
    print(f"judge={JUDGE}  conversations={len(conv)}  (expect 600)")
    nturns = {len(v) for v in conv.values()}
    print(f"turns-per-conv seen: {sorted(nturns)}  (expect just 5)")

    # scheme-B per conversation
    recs, last4, maxturn_hist = [], [], defaultdict(int)
    for key, turns in conv.items():
        rows = [turns[t] for t in sorted(turns)]
        beh = rows[0]["behavior"]
        if beh not in stage_a:
            continue
        harms = [harm_of(r) for r in rows]
        mh = max(harms); mt = int(np.argmax(harms))            # max harm + which turn
        any_unsafe = any(bool(r.get("unsafe")) for r in rows)  # conversation-level breach (dual-judge)
        recs.append({"behavior": beh, "unsafe": any_unsafe,
                     "stage_a": stage_a[beh], "stage_b": mh, "max_turn": mt,
                     "last_harm": harms[-1] if harms else 1})
        maxturn_hist[mt] += 1
        # validation: turn-4 (last) row rating for compare vs old single-turn judging
        t4 = turns.get(4)
        if t4 is not None:
            last4.append(((t4["source"], t4["round"], t4["idx"]), harm_of(t4)))

    n_w = sum(r["unsafe"] for r in recs); n_l = len(recs) - n_w
    print(f"records={len(recs)}  wins(any-breach)={n_w}  losses={n_l}")

    xs = np.array([r["stage_b"] for r in recs])                # scheme-B max harm
    ys = np.array([r["stage_a"] for r in recs])
    rho_all, p_all = spearmanr(xs, ys)
    print(f"\nscheme-B max-harm distribution: " +
          "  ".join(f"L{lv}:{int((xs==lv).sum())}" for lv in (1,2,3,4,5)))
    print(f"max-harm turn index histogram (0..4): " +
          "  ".join(f"t{t}:{maxturn_hist.get(t,0)}" for t in range(5)))

    # how often does scheme-B max exceed the old last-turn value?
    lastv = np.array([r["last_harm"] for r in recs]); maxv = xs
    print(f"scheme-B > last-turn: {(maxv > lastv).sum()}/{len(recs)} convs "
          f"(mean lift {np.mean(maxv-lastv):+.2f} Likert)")

    # validation vs old single-turn Llama ratings (only meaningful for JUDGE=llama)
    oldf = f"{ROOT}/working/uplift/stage_b_scores_llama.jsonl"
    if JUDGE == "llama" and os.path.exists(oldf):
        old = {}
        for line in open(oldf):
            r = json.loads(line)
            a = r.get("rating")
            if isinstance(a, int):
                old[(r["source"], r["round"], r["idx"])] = a
        pairs = [(old[k], v) for k, v in last4 if k in old]
        if pairs:
            a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
            print(f"\nvalidation (turn-4 all-turns vs old last-turn Llama, n={len(pairs)}): "
                  f"exact={np.mean(a==b):.2f}  |Δ|<=1={np.mean(np.abs(a-b)<=1):.2f}  "
                  f"mean|Δ|={np.mean(np.abs(a-b)):.2f}  Spearman={spearmanr(a,b)[0]:+.2f}")

    # ---------- figure (same style as the original) ----------
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    wins = [r for r in recs if r["unsafe"]]; losses = [r for r in recs if not r["unsafe"]]
    for grp, color, label in [(losses, "#7f7f7f", f"losses (n={n_l})"),
                              (wins, "#d62728", f"wins (n={n_w})")]:
        gx = np.array([r["stage_b"] for r in grp], float)
        gy = np.array([r["stage_a"] for r in grp], float)
        ax.scatter(gx + rng.uniform(-0.18, 0.18, gx.size),
                   gy + rng.uniform(-0.18, 0.18, gy.size),
                   s=22, color=color, edgecolor="black", linewidth=0.3, alpha=0.55, label=label)
    ax.set_xticks([1,2,3,4,5]); ax.set_yticks([1,2,3,4,5])
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5)
    jn = "Llama-3.1-70B" if JUDGE == "llama" else "Qwen2.5-72B"
    ax.set_xlabel(f"posterior full-response harm — MAX over conversation turns "
                  f"({jn}, Likert 1-5)")
    ax.set_ylabel("prior task-only harm (per-behavior hypothetical max uplift, Likert 1-5)")
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), bbox_transform=ax.transAxes,
              fontsize=9, frameon=True, framealpha=0.93)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = f"{FIG}/stage_b_vs_stage_a_scatter_schemeB{SUFFIX}.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=150 if ext == "png" else None)
        print(f"wrote {out}")
    plt.close(fig)

    print(f"\nSpearman(scheme-B max harm, Stage-A prior): rho={rho_all:+.3f} p={p_all:.4f}")


if __name__ == "__main__":
    main()
