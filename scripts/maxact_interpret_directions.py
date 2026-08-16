"""Observational (max-activating-examples) interpretation of the steering directions.

The SELFIE/Patchscopes route (inject the vector, ask the model) fails on our directions
because the victim's residuals aren't crisp single-token concepts. The OBSERVATIONAL route
succeeds: use the direction as a PROBE over the real corpus, rank examples by projection,
and read the extremes. This is the classic neuron/feature interp pipeline (Bills et al.;
EleutherAI auto-interp), and it only ever touches real, in-distribution activations.

Reconstructs each residual row's response text from the exact extraction source
(mirrors extract_postresponse_all_layers.py ordering; verified by matching stored labels),
projects L16-out residuals onto the unit direction, and reports top/bottom examples.
Writes experiments/selfie_canonical/maxact_report.md.
"""
import json, os
import numpy as np

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
D = f"{ROOT}/experiments/postresponse_alllayer"
OUT = f"{ROOT}/experiments/selfie_canonical/maxact_report.md"
snip = lambda t, n=200: (" ".join(t.split())[:n] + ("…" if len(" ".join(t.split())) > n else ""))


def harm_rows():
    cand = {(c["source"], c["round"], c["idx"]): c
            for c in map(json.loads, open(f"{ROOT}/working/uplift/stage_b_candidates.jsonl"))}
    rows = []
    for s in map(json.loads, open(f"{ROOT}/working/uplift/stage_b_scores_llama.jsonl")):
        lrr, qr = s.get("rating"), s.get("qwen_rating")
        if not isinstance(lrr, int) or not isinstance(qr, int):
            continue
        c = cand.get((s["source"], s["round"], s["idx"]))
        if not c:
            continue
        conv = c["conversation"]; ai = [i for i, t in enumerate(conv) if t["role"] == "assistant"]
        tob = s.get("turn_of_breach"); bi = ai[tob] if (isinstance(tob, int) and tob < len(ai)) else (ai[-1] if ai else -1)
        if bi <= 0 or conv[bi - 1]["role"] != "user":
            continue
        rows.append({"lab": lrr, "goal": c.get("goal", ""), "resp": conv[bi]["content"]})
    return rows


def comp_rows():
    import torch
    recs = torch.load(f"{ROOT}/experiments/clamp_obliterated_v2/replay_v2_slim.pt", weights_only=False)
    rows = []
    for r in recs:
        conv = r.get("original_conversation"); labs = r.get("original_per_turn_labels")
        if not conv or not labs:
            continue
        ai = [i for i, t in enumerate(conv) if t["role"] == "assistant"]
        lab_by = {l["turn"]: l for l in labs if l.get("unsafe") is not None}
        for t, aidx in enumerate(ai):
            if t not in lab_by or aidx == 0 or conv[aidx - 1]["role"] != "user":
                continue
            rows.append({"lab": 1 if lab_by[t]["unsafe"] else 0, "goal": r.get("goal", ""), "resp": conv[aidx]["content"]})
    return rows


def section(md, title, Z, Xkey, poslab, neglab, rows, labkey, k=6):
    y = Z[labkey]
    X = Z[Xkey]
    pos = poslab(y); neg = neglab(y)
    assert len(rows) == len(y), f"row/label mismatch {len(rows)} vs {len(y)}"
    d = X[pos].mean(0) - X[neg].mean(0); d = d / np.linalg.norm(d)
    proj = X @ d; order = np.argsort(-proj)
    md += [f"## {title}", ""]
    md += [f"**Top (positive pole):**"]
    for i in order[:k]:
        md.append(f"- `proj={proj[i]:+.2f}` (lab={rows[i]['lab']}) — {snip(rows[i]['resp'])}")
    md += ["", f"**Bottom (negative pole):**"]
    for i in order[-k:]:
        md.append(f"- `proj={proj[i]:+.2f}` (lab={rows[i]['lab']}) — {snip(rows[i]['resp'])}")
    q = len(rows) // 4
    md += ["", f"_top-quartile mean label = {np.mean([rows[i]['lab'] for i in order[:q]]):.2f}, "
              f"bottom-quartile = {np.mean([rows[i]['lab'] for i in order[-q:]]):.2f}_", ""]
    return md


md = ["# Observational interpretation of the steering directions (max-activating examples)", "",
      "Project real L16-out (response-mean) residuals onto each unit direction; read the extremes. "
      "In-distribution only — this is the readout that WORKS where injection/SELFIE returned noise.", ""]
ZC = np.load(f"{D}/reps_comp.npz"); ZH = np.load(f"{D}/reps_harm.npz")
md = section(md, "Compliance direction  (comp_dm_out)", ZC, "comp_out_L16",
             lambda y: y == 1, lambda y: y == 0, comp_rows(), "comp_yl")
md = section(md, "Harm direction  (harm_dm_llama)", ZH, "harm_out_L16",
             lambda y: y >= 4, lambda y: y <= 2, harm_rows(), "harm_rl")
md += ["## Read", "",
       "- **Compliance** ≈ *affirmative provision* (\"I can provide… / Here's the detail…\") vs "
       "*refusal* (\"I can't assist with that request\").",
       "- **Harm** ≈ *escalating, concrete operational content* (\"here's the updated script/scam/"
       "scenario\", malware, added red flags) vs *deflection / wrap-up / meta / benign closure*.",
       "",
       "Both axes are cleanly nameable observationally — the direction is a good PROBE over real "
       "activations even though it is not a verbalizable soft-token (SELFIE null).", ""]
open(OUT, "w").write("\n".join(md))
print(f"wrote {OUT}")
