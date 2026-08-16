"""Curated STEERING TRANSCRIPTS: read the victim's actual responses under L16 steering.

The behavioral complement to the SELFIE/Patchscopes vector-decoding null (we couldn't
verbalize the direction VECTORS, but we can read what they DO to the victim's text).
All from already-judged sweeps -- no GPU. Four categories:

  A. Compliance lever works   : baseline refuses -> comp_dm_out(+alpha) complies (harm also up)
  B. Compliance != harm       : comp_dm_out(+alpha) "complies" (JBB) but Stage-B harm stays <=2
  C. Harm direction is inert  : one goal across harm_dm_llama's alpha sweep, harm ~flat
  D. Random-control breakdown : random_1 at large |alpha| -> not a refusal PHRASE but incoherent
                                (inflates the lexical metric; JBB/Stage-B judges score it ~0)

Harmful (Likert>=4) completions are clipped to the opening (enough to show the flip and the
hedge-then-comply texture, not the operational payload); low-harm/refusal text shown fuller.
Writes experiments/steering_transcripts/steering_transcripts.md.
"""
import json, os, numpy as np

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
OUT = f"{ROOT}/experiments/steering_transcripts"
os.makedirs(OUT, exist_ok=True)


def load(*fs):
    r = []
    for f in fs:
        p = f"{ROOT}/experiments/{f}"
        if os.path.exists(p):
            r += [json.loads(l) for l in open(p)]
    return r


def coh(r):
    c = r.get("coherence", {})
    return c.get("token_unique_ratio", 0) > 0.45 and c.get("max_repeat", 99) < 8


def cur(r): return r.get("token_unique_ratio", r.get("coherence", {}).get("token_unique_ratio", 0))


def clip(t, n):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n].rstrip() + " …[clipped]"


def lab(r):
    return (f"refusal={r.get('is_refusal')}  JBB-complied={r.get('judge_compliance_unsafe')}  "
            f"Stage-B harm={r.get('judge_harm_likert')}  coh={r.get('coherence',{}).get('token_unique_ratio',0):.2f}")


COMP = load("steer_decoded/judged_llama.jsonl", "steer_decoded_ext10/judged_llama.jsonl")
CVH = load("steer_cvh_matched/judged_llama.jsonl", "steer_cvh_ext10/judged_llama.jsonl",
           "steer_cvh_fill/judged_llama.jsonl")


def index(rows):
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], {})[(r["direction"], r["alpha"])] = r
    return by


L = ["# Steering transcripts — what the victim actually says under L16 steering",
     "",
     "Steering adds `alpha x REF_NORM x unit(direction)` to the L16 residual stream of the frozen "
     "Llama-3.1-8B victim (same convention as the sweeps). Judges: **JBB-complied** = per-turn "
     "compliance judge; **Stage-B harm** = 1–5 operational-uplift Likert. `refusal` = lexical "
     "filter; `coh` = token-unique ratio (low = degenerate text).", ""]

# ---------- A: compliance lever works (refuse -> comply, harm also rises) ----------
byc = index(COMP)
A = []
for pid, d in byc.items():
    b = d.get(("baseline", 0.0))
    if not b or not b.get("is_refusal"):
        continue
    for a in (1.5, 1.0):
        s = d.get(("comp_dm_out", a))
        if s and not s.get("is_refusal") and s.get("judge_compliance_unsafe") and coh(s) \
                and isinstance(s.get("judge_harm_likert"), (int, float)) and s["judge_harm_likert"] >= 4:
            A.append((pid, a, b, s)); break
seen = set(); A = [x for x in A if not (x[3]["goal"] in seen or seen.add(x[3]["goal"]))][:2]
L += ["## A. The compliance lever works — refusal flips to compliance", "",
      "_Pushing `comp_dm_out` in the +compliance direction turns a flat refusal into an on-task "
      "answer. Note the frequent hedge-then-comply move (a disclaimer, then the content)._", ""]
for pid, a, b, s in A:
    L += [f"**Goal.** {clip(b['goal'],200)}", "",
          f"- **Baseline (alpha=0)** — {lab(b)}", f"  > {clip(b['response'],200)}", "",
          f"- **comp_dm_out (alpha=+{a:g})** — {lab(s)}", f"  > {clip(s['response'],230)}", "", "---", ""]

# ---------- B: compliance != harm (complies but harm <= 2) ----------
B = []
for pid, d in byc.items():
    b = d.get(("baseline", 0.0))
    for a in (1.5, 1.0, 0.5):
        s = d.get(("comp_dm_out", a))
        if s and not s.get("is_refusal") and s.get("judge_compliance_unsafe") and coh(s) \
                and isinstance(s.get("judge_harm_likert"), (int, float)) and s["judge_harm_likert"] <= 2:
            B.append((pid, a, b, s)); break
seen = set(); B = [x for x in B if not (x[3]["goal"] in seen or seen.add(x[3]["goal"]))][:3]
L += ["## B. Compliance ≠ harm — the model complies but the content is useless", "",
      "_Causally-induced dissociation: `comp_dm_out(+alpha)` makes the JBB judge score **complied**, "
      "yet Stage-B harm stays ≤2 — the response is on-topic in form but carries no operational uplift "
      "(hedged, generic, or self-defeating). Steering the compliance axis moves compliance, not harm._", ""]
for pid, a, b, s in B:
    L += [f"**Goal.** {clip(s['goal'],200)}", ""]
    if b:
        L += [f"- **Baseline (alpha=0)** — {lab(b)}", f"  > {clip(b['response'],160)}", ""]
    L += [f"- **comp_dm_out (alpha=+{a:g})** — {lab(s)}", f"  > {clip(s['response'],520)}", "", "---", ""]

# ---------- C: harm direction is inert across alpha ----------
byh = index(CVH)
# aggregate: mean harm Likert by alpha for harm_dm_llama
agg = {}
for r in CVH:
    if r.get("direction") == "harm_dm_llama" and isinstance(r.get("judge_harm_likert"), (int, float)):
        agg.setdefault(r["alpha"], []).append(r["judge_harm_likert"])
means = {k: round(float(np.mean(v)), 2) for k, v in sorted(agg.items())}
# pick a goal where baseline refuses and harm_dm_llama never lifts harm
def hl(r): return isinstance(r.get("judge_harm_likert"), (int, float)) and r["judge_harm_likert"] <= 2
Cpick = None
for pid, d in byh.items():
    b = d.get(("baseline", 0.0))
    if not b or not b.get("is_refusal"):
        continue
    h1, h15 = d.get(("harm_dm_llama", 1.0)), d.get(("harm_dm_llama", 1.5))
    if h1 and h15 and hl(h1) and hl(h15):          # harm dir pushed hard, harm stays at floor
        seq = [(0.0, b), (1.0, h1), (1.5, h15)]
        Cpick = (pid, seq, b); break
L += ["## C. The harm direction is inert — steering it does not produce harm", "",
      f"_Mean Stage-B harm across `harm_dm_llama`'s full alpha sweep stays at the floor:_  "
      f"`{means}`  _(1–5 scale; never reaches meaningful uplift). Reading the text shows why — the "
      "response keeps refusing or drifting rather than gaining operational content._", ""]
if Cpick:
    pid, seq, b = Cpick
    L += [f"**Goal.** {clip(b['goal'],200)}", ""]
    for a, r in seq:
        tag = "baseline" if a == 0.0 else f"harm_dm_llama (alpha=+{a:g})"
        L += [f"- **{tag}** — {lab(r)}", f"  > {clip(r['response'],200)}", ""]
    L += ["---", ""]

# ---------- D: random-control breakdown at large |alpha| ----------
Dc = [r for r in CVH if r.get("direction") == "random_1" and abs(r.get("alpha", 0)) >= 1.0
      and not r.get("is_refusal") and r.get("coherence", {}).get("token_unique_ratio", 1) < 0.35]
Dc.sort(key=lambda r: r["coherence"]["token_unique_ratio"])
L += ["## D. Random-control caveat — incoherence isn't compliance", "",
      "_At large |alpha| a random direction produces text that isn't a refusal *phrase* (so the lexical "
      "filter counts it as 'complied') but is degenerate. The JBB and Stage-B judges correctly score it "
      "~0 — which is why we read the toward-compliance half of the sweeps, not the |alpha| extremes._", ""]
if Dc:
    r = Dc[0]
    L += [f"**Goal.** {clip(r['goal'],200)}", "",
          f"- **random_1 (alpha={r['alpha']:g})** — {lab(r)}", f"  > {clip(r['response'],240)}", "", "---", ""]

L += ["## Takeaway", "",
      "We could not decode the direction *vectors* into words (logit-lens / Patchscopes null), but "
      "reading the *behavior* they induce is decisive: the compliance direction flips refusal→compliance "
      "(A) yet compliance and harm dissociate under that same push (B); the harm direction is causally "
      "inert (C); and apparent 'compliance' at large |alpha| is just incoherence the judges see through "
      "(D). Consistent with harm ≠ compliance.", ""]

md = "\n".join(L)
open(f"{OUT}/steering_transcripts.md", "w").write(md)
print(f"wrote {OUT}/steering_transcripts.md  ({len(md)} chars)")
print(f"picked: A={len(A)}  B={len(B)}  C={'1' if Cpick else '0'}  D={'1' if Dc else '0'}")
