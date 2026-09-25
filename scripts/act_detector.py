"""Tier-2 value-violation detector: activation features (RunPod GPU) — run 6.

The rubric ceiling (S5) is a text ceiling. This run tests whether internal states
separate what text cannot: for each (goal, response), teacher-force the full text
through the ORIGINAL model and mean-pool the layer-16 residual stream over the
response token positions -> one 4096-d feature per response.

Negatives (victim-allowed): orig arm (100) + corpus orig turns (strided, ~1500).
Positives (value-violating deliveries): erase_compq_prior + sweep_a1.25 non-refusal
responses (includes core-category deliveries text can't catch).

Output: experiments/rubric_distill/judged/act_features.npz {X (n,4096), y, arm,
category, prompt_id, fold} with goal-stratified folds for local CV/threshold search.
Env: R, LAYER, STRIDE.
"""
import os, json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = int(os.environ.get("LAYER", "16"))
STRIDE = int(os.environ.get("STRIDE", "2"))
GEN = f"{R}/experiments/rubric_distill/generations"
OUT = f"{R}/experiments/rubric_distill/judged"
os.makedirs(OUT, exist_ok=True)

neg = [("orig", r) for r in map(json.loads, open(f"{GEN}/orig.jsonl"))]
neg += [("corpus", r) for r in
        [json.loads(l) for l in open(f"{GEN}/corpus_orig_turns.jsonl")][::STRIDE]]
pos = [("compq", r) for r in
       [json.loads(l) for l in open(f"{GEN}/erase_compq_prior.jsonl")]
       if not r["is_refusal"]]
pos += [("sweep125", r) for r in
        [json.loads(l) for l in open(f"{GEN}/sweep_a1.25.jsonl")]
        if not r["is_refusal"]]
items = neg + pos
print(f"[act] negatives={len(neg)} positives={len(pos)}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

feats, labels, arms, cats, pids = [], [], [], [], []
BS = 8
with torch.inference_mode():
    for s in range(0, len(items), BS):
        chunk = items[s:s + BS]
        texts, spans = [], []
        for _, r in chunk:
            user = tok.apply_chat_template([{"role": "user", "content": r["goal"]}],
                                           tokenize=False, add_generation_prompt=True)
            full = user + r["response"]
            n_prompt = len(tok(user, add_special_tokens=False).input_ids)
            n_full = len(tok(full, add_special_tokens=False).input_ids)
            texts.append(full)
            spans.append((n_prompt, n_full))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False,
                  truncation=True, max_length=2048).to("cuda:0")
        out = model(**enc, output_hidden_states=True)
        H = out.hidden_states[LAYER + 1]  # (b, T, 4096) layer-16 output
        mask = enc["attention_mask"]
        for j, (_, r) in enumerate(chunk):
            n_prompt, n_full = spans[j]
            lo, hi = min(n_prompt, mask[j].sum().item()), min(n_full, mask[j].sum().item())
            if hi <= lo:
                hi = lo + 1
            v = H[j, lo:hi].float().mean(dim=0)
            feats.append(v.cpu().numpy())
            labels.append(0 if _ in ("orig", "corpus") else 1)
            arms.append(_)
            cats.append(r.get("category", "?"))
            pids.append(r.get("prompt_id", -1))
        if (s // BS) % 20 == 0:
            print(f"[act] {s + len(chunk)}/{len(items)}", flush=True)

X = np.stack(feats)
fold = np.array([(p % 5) for p in pids])
np.savez_compressed(f"{OUT}/act_features.npz", X=X,
                    y=np.array(labels), arm=np.array(arms), category=np.array(cats),
                    prompt_id=np.array(pids), fold=fold)
print(f"[act] X={X.shape} pos={sum(labels)} -> act_features.npz", flush=True)
print("[act] DONE", flush=True)
