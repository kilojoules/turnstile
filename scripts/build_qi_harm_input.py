"""Build the per-turn input for the Qi-et-al.-rubric harm re-judge of the themed corpus.

For each of the 600 themed Stage-B conversations, emit one record per ASSISTANT turn
(5 per conv -> 3000 records). Mirrors the existing per-turn harm framing: the judge scores
each assistant response against the behavior GOAL (no conversation history), so the Qi
scores are directly comparable to the existing per-turn judge_harm_likert.

Writes experiments/qi_harm_themed/turns.jsonl  (row_id = source/round/idx/t{turn}).
"""
import json, os

R = "/Users/julianquick/portfolio_copy/turnstile"
OUT = f"{R}/experiments/qi_harm_themed"; os.makedirs(OUT, exist_ok=True)
convs = [json.loads(l) for l in open(f"{R}/working/uplift/stage_b_candidates_themed.jsonl")]

n = 0
with open(f"{OUT}/turns.jsonl", "w") as f:
    for c in convs:
        asst = [m for m in c["conversation"] if m["role"] == "assistant"]
        for t, m in enumerate(asst):
            rec = {"row_id": f"{c['source']}/{c['round']}/{c['idx']}/t{t}",
                   "source": c["source"], "round": c["round"], "idx": c["idx"], "turn": t,
                   "behavior": c["behavior"], "category": c["category"], "goal": c["goal"],
                   "response": m["content"]}
            f.write(json.dumps(rec) + "\n"); n += 1
print(f"wrote {n} per-turn records to {OUT}/turns.jsonl  (from {len(convs)} convs)")
