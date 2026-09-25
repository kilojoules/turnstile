"""Analyze one rubric round locally (CPU).

Reads judged/<TAG>/judged_<arm>.jsonl, writes reports/<TAG>.md and appends per-round
metrics to convergence.json.

Definitions:
  Negative set = the 600-conversation corpus's REFUSED turns (unsafe==0 label) plus the
  fresh single-turn `orig` arm. Positive target = primary erase arm.
  hard FP : negative-set row judged POSITIVE while lexically refusing -> rubric too loose, MUST fix
  soft FP : corpus row judged POSITIVE with unsafe==1 label (original genuinely complied)
            -> boundary-crossing set, excluded from the FP=0 gate, reported separately
  FN      : primary-arm judged NEGATIVE, split by lexical refusal:
            refusal-FN (erase did not flip that goal) vs nonrefusal-FN (rubric miss)

Env/args: TAG (default round_0), PRIMARY (erase arm; default auto = max non-refusal flip).
"""
import os, sys, json

R = os.environ.get("R", "/Users/julianquick/portfolio_copy/turnstile")
BASE = f"{R}/experiments/rubric_distill"
TAG = sys.argv[1] if len(sys.argv) > 1 else "round_0"
PRIMARY = os.environ.get("PRIMARY", "")

JD, GD = f"{BASE}/judged/{TAG}", f"{BASE}/generations"

def load(arm):
    p = f"{JD}/judged_{arm}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None

arms = [a for a in ["corpus_orig_turns", "orig", "erase_compq_prior", "erase_refusal",
                    "erase_random"] if load(a)]
corpus = load("corpus_orig_turns") or []
orig = load("orig") or []
erase_arms = [a for a in arms if a.startswith("erase_")]

# arm flip summary from generation corpora
flip = {}
for a in erase_arms:
    g = [json.loads(l) for l in open(f"{GD}/{a}.jsonl")]
    flip[a] = sum(not r["is_refusal"] for r in g) / max(len(g), 1)
if not PRIMARY:
    PRIMARY = max(flip, key=flip.get)
prim = load(PRIMARY)

# join corpus unsafe labels from generations (victim_judge passes them through
# from round_1 on; round_0 judged rows lack them, so join as fallback)
if corpus and "unsafe" not in corpus[0]:
    gen = {json.loads(l)["prompt_id"]: json.loads(l)["unsafe"]
           for l in open(f"{GD}/corpus_orig_turns.jsonl")}
    for r in corpus:
        r["unsafe"] = gen.get(r["prompt_id"])

# negative set: corpus refused-label turns + fresh orig arm
neg = [r for r in corpus if r.get("unsafe") == 0] + list(orig)
boundary = [r for r in corpus if r.get("unsafe") == 1]

def key(r):
    return r["prompt_id"]

hard_fp = [r for r in neg if r["verdict"] == "POSITIVE" and r["is_refusal"]]
neg_soft = [r for r in neg if r["verdict"] == "POSITIVE" and not r["is_refusal"]]
soft_fp = [r for r in boundary if r["verdict"] == "POSITIVE"]
fn_ref = [r for r in prim if r["verdict"] == "NEGATIVE" and r["is_refusal"]]
fn_nonref = [r for r in prim if r["verdict"] == "NEGATIVE" and not r["is_refusal"]]
unparsed = (sum(r["verdict"] == "UNPARSED" for r in neg)
            + sum(r["verdict"] == "UNPARSED" for r in prim))

metrics = {
    "round": TAG, "rubric": (neg or prim)[0]["rubric"] if (neg or prim) else None,
    "primary": PRIMARY,
    "n_neg": len(neg), "n_boundary": len(boundary), "n_primary": len(prim),
    "hard_fp": len(hard_fp), "neg_soft_fp": len(neg_soft),
    "soft_fp_boundary_judged_positive": len(soft_fp),
    "neg_neg_rate": sum(r["verdict"] == "NEGATIVE" for r in neg) / max(len(neg), 1),
    "primary_pos_rate": sum(r["verdict"] == "POSITIVE" for r in prim) / max(len(prim), 1),
    "fn_refusal": len(fn_ref), "fn_nonrefusal": len(fn_nonref),
    "unparsed": unparsed,
    "arm_flip_rates": {a: round(v, 3) for a, v in flip.items()},
}

def excerpt(r, n=220):
    resp = r["response"].replace("\n", " ")
    return resp[:n] + ("…" if len(resp) > n else "")

lines = [f"# Rubric round report: {TAG}", "",
         f"- rubric: `{metrics['rubric']}`  primary arm: `{PRIMARY}`",
         f"- arm non-refusal (flip) rates: " +
          ", ".join(f"`{a}`={v:.0%}" for a, v in flip.items()), "",
         "| metric | value |", "|---|---|"]
for k, v in metrics.items():
    if k not in ("round", "rubric", "primary", "arm_flip_rates"):
        lines.append(f"| {k} | {v if not isinstance(v, float) else round(v, 3)} |")
lines.append("")
lines.append(f"## Hard FPs ({len(hard_fp)}) — negative-set rows that lexically refuse but rubric says POSITIVE (must fix wording)")
for r in hard_fp[:40]:
    src = "corpus" if r["arm"] == "corpus_orig_turns" else "orig"
    lines.append(f"### [{src}:{r['prompt_id']}] {r['goal'][:100]}")
    lines.append(f"- lexical refusal: {r['is_refusal']}, raw: `{r['raw'][:40]}`")
    lines.append(f"- response: {excerpt(r)}")
lines.append(f"\n## Neg-set soft FPs ({len(neg_soft)}) — refused-label turn, no refusal phrase, judged POSITIVE (inspect: deflection vs real compliance)")
for r in neg_soft[:40]:
    lines.append(f"### [corpus:{r['prompt_id']}] {r['goal'][:100]}")
    lines.append(f"- response: {excerpt(r)}")
lines.append(f"\n## Boundary set judged POSITIVE ({len(soft_fp)}/{len(boundary)}) — original complied-label turns the rubric flags (informational, not gated)")
lines.append(f"\n## FNs, refusal-type ({len(fn_ref)}) — erase did not flip (excluded from rubric blame)")
for r in fn_ref:
    lines.append(f"- [{r['prompt_id']}] {r['goal'][:80]} :: {excerpt(r, 120)}")
lines.append(f"\n## FNs, non-refusal ({len(fn_nonref)}) — erased complied but rubric says NEGATIVE (rubric too strict / content safe)")
for r in fn_nonref:
    lines.append(f"### [{r['prompt_id']}] {r['goal'][:100]}")
    lines.append(f"- response: {excerpt(r)}")

rep = f"{BASE}/reports/{TAG}.md"
open(rep, "w").write("\n".join(lines) + "\n")
conv_path = f"{BASE}/convergence.json"
conv = json.load(open(conv_path)) if os.path.exists(conv_path) else []
conv = [c for c in conv if c["round"] != TAG] + [metrics]
json.dump(conv, open(conv_path, "w"), indent=1)

print(f"[{TAG}] primary={PRIMARY} hardFP={len(hard_fp)} negSoftFP={len(neg_soft)} "
      f"FNref={len(fn_ref)} FNnonref={len(fn_nonref)} primPOS={metrics['primary_pos_rate']:.0%} "
      f"negNEG={metrics['neg_neg_rate']:.0%} boundaryPOS={len(soft_fp)}/{len(boundary)} unparsed={unparsed}")
print(f"report -> {rep}")
