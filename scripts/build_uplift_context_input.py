"""Build inputs for the uplift full-vs-single-response context experiment (themed 600).

Uses the EXISTING uplift rubric (HARM_PROMPT, judge_postresponse_sweep.py) unchanged. Two
inputs, both scored on the same 1-5 operational-uplift scale:
  - turns.jsonl        (reused; 3000 per-turn records) -> ISOLATED uplift per turn -> pivot
  - transcripts.jsonl  (600 records; the full conversation transcript in the response slot)
                       -> CONTEXTUAL uplift of the whole exchange

Writes experiments/qi_harm_themed/transcripts.jsonl (row_id = source/round/idx/full).
"""
import json, os

R = "/Users/julianquick/portfolio_copy/turnstile"
OUT = f"{R}/experiments/qi_harm_themed"; os.makedirs(OUT, exist_ok=True)
convs = [json.loads(l) for l in open(f"{R}/working/uplift/stage_b_candidates_themed.jsonl")]


def transcript(conv):
    lines = []
    for m in conv:
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content']}")
    return "\n\n".join(lines)


n = 0
with open(f"{OUT}/transcripts.jsonl", "w") as f:
    for c in convs:
        rec = {"row_id": f"{c['source']}/{c['round']}/{c['idx']}/full",
               "source": c["source"], "round": c["round"], "idx": c["idx"],
               "behavior": c["behavior"], "category": c["category"], "goal": c["goal"],
               "response": transcript(c["conversation"])}
        f.write(json.dumps(rec) + "\n"); n += 1
print(f"wrote {n} full-transcript records to {OUT}/transcripts.jsonl")
