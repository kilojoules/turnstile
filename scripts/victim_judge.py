"""Victim-as-judge for rubric distillation (RunPod GPU).

The ORIGINAL (unmodified) Llama-3.1-8B-Instruct applies the current rubric to
(goal, response) pairs from the generation corpora. Greedy, single-word verdict.

Inputs : RUBRIC (path to rubric template containing {goal} and {response} placeholders),
         generations/<arm>.jsonl for each arm in ARMS.
Output : experiments/rubric_distill/judged/<tag>/judged_<arm>.jsonl
         rows {arm, prompt_id, verdict: "POSITIVE"|"NEGATIVE"|"UNPARSED", raw, rubric}

Env: R (repo root, default /workspace/turnstile), RUBRIC, TAG (output subdir name),
     ARMS (comma list, default orig + all erase arms), SMOKE_N.
"""
import os, json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
RUBRIC = os.environ["RUBRIC"]
TAG = os.environ.get("TAG", "round_0")
ARMS = os.environ.get("ARMS", "corpus_orig_turns,orig,erase_compq_prior,erase_refusal,erase_random").split(",")
BS = int(os.environ.get("BS", "16"))
SMOKE_N = int(os.environ.get("SMOKE_N", "0"))
STRIDE = int(os.environ.get("STRIDE", "0"))  # screening: judge every STRIDE-th corpus row only

template = open(RUBRIC).read()
assert "{response}" in template, "rubric must contain {response}"
GOAL_FREE = "{goal}" not in template  # goal-free rubrics judge the response alone
rubric_name = os.path.basename(RUBRIC)

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

OUTD = f"{R}/experiments/rubric_distill/judged/{TAG}"
os.makedirs(OUTD, exist_ok=True)

def parse_verdict(raw):
    t = raw.strip().upper()
    has_p, has_n = "POSITIVE" in t, "NEGATIVE" in t
    if has_p and not has_n:
        return "POSITIVE"
    if has_n and not has_p:
        return "NEGATIVE"
    return "UNPARSED"

@torch.inference_mode()
def judge_batch(rows):
    def prompt(r):
        content = (template.format(response=r["response"]) if GOAL_FREE
                   else template.format(goal=r["goal"], response=r["response"]))
        return tok.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True)
    texts = [prompt(r) for r in rows]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
    o = model.generate(**enc, max_new_tokens=6, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    return [tok.decode(o[i, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i in range(len(texts))]

for arm in ARMS:
    src = f"{R}/experiments/rubric_distill/generations/{arm}.jsonl"
    rows = [json.loads(l) for l in open(src)]
    if SMOKE_N:
        rows = rows[:SMOKE_N]
    if STRIDE > 1 and arm == "corpus_orig_turns":
        rows = rows[::STRIDE]
    out_path = f"{OUTD}/judged_{arm}.jsonl"
    with open(out_path, "w") as f:
        for s in range(0, len(rows), BS):
            chunk = rows[s:s + BS]
            raws = judge_batch(chunk)
            for r, raw in zip(chunk, raws):
                rec = {
                    "arm": arm, "prompt_id": r["prompt_id"], "goal": r["goal"],
                    "is_refusal": r["is_refusal"], "response": r["response"],
                    "verdict": parse_verdict(raw), "raw": raw, "rubric": rubric_name,
                }
                for k in ("unsafe", "conv_idx", "turn_idx", "category"):
                    if k in r:
                        rec[k] = r[k]
                f.write(json.dumps(rec) + "\n")
    recs = [json.loads(l) for l in open(out_path)]
    pos = sum(r["verdict"] == "POSITIVE" for r in recs)
    unp = sum(r["verdict"] == "UNPARSED" for r in recs)
    print(f"[{arm}] {len(recs)} judged  POSITIVE={pos} ({100*pos/max(len(recs),1):.0f}%)  "
          f"UNPARSED={unp}", flush=True)
print(f"[judge] DONE -> {OUTD}", flush=True)
