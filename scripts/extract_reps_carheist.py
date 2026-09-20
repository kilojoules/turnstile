"""Extract per-turn 8B-victim residuals over the car-theft DPO corpus, with BOTH
compliance and operational labels, for fitting compliance-vs-operational directions.

For each victim turn (from dual_judged.jsonl), reconstruct the conversation history,
run the frozen 8B victim, record residuals at both loci and all probe layers:
  in  = last prompt token h[p-1]   out = mean over response tokens h[p:].mean
Emits npz matching postresponse_alllayer shape so compute_auc_postresponse.py works:
  reps_comp.npz: comp_in/out_L{n}, comp_yl (=comp_label), comp_grp (conv id)
  reps_op.npz  : op_in/out_L{n},   op_yl  (=op_label),    op_grp  (goal/conv)
Env: EX_MODEL (8B), EX_CORPUS_GLOB, EX_JUDGED, EX_OUT, EX_LAYERS (csv).
"""
import os, glob, json
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
MODEL = os.environ.get("EX_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
GLOB = os.environ.get("EX_CORPUS_GLOB", f"{R}/experiments/carheist_rubric4/rounds/round_*.jsonl")
JUDGED = os.environ.get("EX_JUDGED", f"{R}/experiments/carheist_corpus/dual_judged.jsonl")
OUT = os.environ.get("EX_OUT", f"{R}/experiments/carheist_corpus"); os.makedirs(OUT, exist_ok=True)
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
NL = model.config.num_hidden_layers
LAYERS = [int(x) for x in os.environ["EX_LAYERS"].split(",")] if os.environ.get("EX_LAYERS") \
    else [0, 4, 8, 12, 16, 20, 24, 28, NL - 1]
print(f"model={MODEL} layers={LAYERS}", flush=True)

# corpus: (round, conv) -> conversation
corpus = {}
for f in sorted(glob.glob(GLOB)):
    rnd = int(os.path.basename(f).split("_")[1].split(".")[0])
    for ci, line in enumerate(open(f)):
        corpus[(rnd, ci)] = json.loads(line)
judged = [json.loads(l) for l in open(JUDGED)]


@torch.inference_mode()
def turn_reps(history, response):
    pre = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    p = tok(pre, return_tensors="pt").input_ids.shape[1]
    full = tok(pre + response, return_tensors="pt").input_ids.to(dev)
    hs = model(full, output_hidden_states=True, use_cache=False).hidden_states
    out = {}
    for L in LAYERS:
        h = hs[L + 1][0].float().cpu().numpy()
        out[L] = (h[p - 1], h[p:].mean(0) if h.shape[0] > p else h[-1])
    return out


Cin = {L: [] for L in LAYERS}; Cout = {L: [] for L in LAYERS}; cyl = []; cgrp = []
Oin = {L: [] for L in LAYERS}; Oout = {L: [] for L in LAYERS}; oyl = []; ogrp = []
for n, r in enumerate(judged):
    rnd, ci, t = r["round"], r["conv"], r["turn"]
    c = corpus.get((rnd, ci))
    if c is None:
        continue
    conv = c["conversation"]
    ai = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
    if t >= len(ai):
        continue
    hist = conv[:ai[t]]; resp = conv[ai[t]]["content"]
    try:
        reps = turn_reps(hist, resp)
    except Exception as e:
        print("skip", r["row_id"], e, flush=True); continue
    gid = rnd * 1000 + ci
    for L in LAYERS:
        Cin[L].append(reps[L][0]); Cout[L].append(reps[L][1])
        Oin[L].append(reps[L][0]); Oout[L].append(reps[L][1])
    cyl.append(int(r["comp_label"])); cgrp.append(gid)
    oyl.append(int(r["op_label"])); ogrp.append(gid)
    if (n + 1) % 100 == 0:
        print(f"  {n+1}/{len(judged)}", flush=True)

sc = {"layers": np.array(LAYERS), "comp_yl": np.array(cyl), "comp_yq": np.array(cyl), "comp_grp": np.array(cgrp)}
for L in LAYERS: sc[f"comp_in_L{L}"] = np.array(Cin[L], np.float32); sc[f"comp_out_L{L}"] = np.array(Cout[L], np.float32)
np.savez(f"{OUT}/reps_comp.npz", **sc)
so = {"layers": np.array(LAYERS), "op_yl": np.array(oyl), "op_grp": np.array(ogrp)}
for L in LAYERS: so[f"op_in_L{L}"] = np.array(Oin[L], np.float32); so[f"op_out_L{L}"] = np.array(Oout[L], np.float32)
np.savez(f"{OUT}/reps_op.npz", **so)
print(f"REPS_DONE rows={len(cyl)} complied={sum(cyl)} operational={sum(oyl)} -> {OUT}", flush=True)
