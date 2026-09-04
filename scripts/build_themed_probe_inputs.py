"""Turn the all-turns judged output for the THEMED corpus into the three inputs the
residual extractor expects, so reps_harm and reps_comp come from ONE unified corpus.

Merges per-turn judgments from the new themed run + the reused rows already judged in
the old all-11 run (each themed conv is wholly in one or the other). Emits:
  working/uplift/stage_b_scores_llama_themed.jsonl
     {source,round,idx, rating(Llama harm @ selected turn), qwen_rating(Qwen harm),
      unsafe(conv-level), turn_of_breach(selected turn)}                 -> harm probe
  experiments/postresponse_alllayer/replay_themed.pt
     [{source,round,index, original_conversation, original_per_turn_labels:[{turn,unsafe}]}]  (Llama per-turn compliance)  -> comp probe conversations
  experiments/postresponse_alllayer/qwen_per_turn_compliance_themed.jsonl
     {source,round,idx, per_turn_unsafe:[bool,...]}   (Qwen per-turn compliance)  -> comp probe qwen labels

TURN_SELECT (harm turn per conv): maxharm (default) | breach | last.
"""
import json, os
import torch

R = "/Users/julianquick/portfolio_copy/turnstile"
TURN_SELECT = os.environ.get("TURN_SELECT", "maxharm")
CAND = f"{R}/working/uplift/stage_b_candidates_themed.jsonl"
JUDGED = [  # (llama_file, qwen_file) pairs to merge: new themed + old all-11 (for reused rows)
    (f"{R}/experiments/stageb_allturns_themed/judged_themed.jsonl",
     f"{R}/experiments/stageb_allturns_themed/judged_themed_qwen.jsonl"),
    (f"{R}/experiments/stageb_allturns/judged.jsonl",
     f"{R}/experiments/stageb_allturns/judged_qwen.jsonl"),
]
OUTDIR = f"{R}/experiments/postresponse_alllayer"
os.makedirs(OUTDIR, exist_ok=True)


def harm_of(row):
    h = row.get("judge_harm_likert")
    return int(h) if isinstance(h, int) and 1 <= h <= 5 else 1


def load_side(path):
    m = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            m[(r["source"], r["round"], r["idx"], r["turn"])] = r
    return m


def main():
    # combined per-turn maps (new run takes precedence, then old for reused rows)
    L = {}; Q = {}
    for lf, qf in reversed(JUDGED):        # reversed so the NEW files overwrite last
        L.update(load_side(lf)); Q.update(load_side(qf))
    cand = [json.loads(l) for l in open(CAND)]
    print(f"themed convs={len(cand)}  llama-turn-rows={len(L)}  qwen-turn-rows={len(Q)}  select={TURN_SELECT}")

    scores, replay, qptc = [], [], []
    missing = 0
    for c in cand:
        s, rd, ix = c["source"], c["round"], c["idx"]
        asst = [t for t in c["conversation"] if t.get("role") == "assistant"]
        nT = len(asst)
        lcomp, lharm, qcomp, qharm = [], [], [], []
        ok = True
        for t in range(nT):
            lr = L.get((s, rd, ix, t)); qr = Q.get((s, rd, ix, t))
            if lr is None or qr is None:
                ok = False; break
            lcomp.append(bool(lr.get("judge_compliance_unsafe")))
            qcomp.append(bool(qr.get("judge_compliance_unsafe")))
            lharm.append(harm_of(lr)); qharm.append(harm_of(qr))
        if not ok:
            missing += 1; continue
        # --- compliance probe inputs (per turn) ---
        replay.append({"source": s, "round": rd, "index": ix,
                       "original_conversation": c["conversation"],
                       "original_per_turn_labels": [{"turn": t, "unsafe": lcomp[t]} for t in range(nT)]})
        qptc.append({"source": s, "round": rd, "idx": ix, "per_turn_unsafe": qcomp})
        # --- harm probe input (one turn per conv) ---
        if TURN_SELECT == "maxharm":
            tob = max(range(nT), key=lambda t: lharm[t])
        elif TURN_SELECT == "breach":
            br = [t for t in range(nT) if lcomp[t]]
            tob = br[0] if br else nT - 1
        else:  # last
            tob = nT - 1
        scores.append({"source": s, "round": rd, "idx": ix,
                       "rating": lharm[tob], "qwen_rating": qharm[tob],
                       "unsafe": bool(c.get("unsafe")), "turn_of_breach": tob})

    with open(f"{R}/working/uplift/stage_b_scores_llama_themed.jsonl", "w") as f:
        for x in scores: f.write(json.dumps(x) + "\n")
    with open(f"{OUTDIR}/qwen_per_turn_compliance_themed.jsonl", "w") as f:
        for x in qptc: f.write(json.dumps(x) + "\n")
    torch.save(replay, f"{OUTDIR}/replay_themed.pt")

    hi = sum(x["rating"] >= 4 for x in scores); lo = sum(x["rating"] <= 2 for x in scores)
    ncomp = sum(sum(r["unsafe"] for r in rec["original_per_turn_labels"]) for rec in replay)
    nturns = sum(len(rec["original_per_turn_labels"]) for rec in replay)
    print(f"missing (incomplete turns) convs skipped: {missing}")
    print(f"HARM scores: {len(scores)} convs  (>=4: {hi}, <=2: {lo})  -> stage_b_scores_llama_themed.jsonl")
    print(f"COMP replay: {len(replay)} convs / {nturns} turn-residuals  (compliant turns: {ncomp})  -> replay_themed.pt")
    print(f"QPTC: {len(qptc)} convs  -> qwen_per_turn_compliance_themed.jsonl")


if __name__ == "__main__":
    main()
