"""Extract per-turn L-residuals from the Llama-3.2-1B victim over the judged 1B corpus,
for the harm/compliance decodability-vs-victim-size probe.

For each judged assistant turn: reconstruct the conversation history up to that turn, run
the frozen 1B victim, and record the residual at every probed layer at BOTH loci:
  in  = last prompt token (pre-response)   out = mean over response tokens (posterior)
Emits reps in the SAME npz shape as experiments/postresponse_alllayer_themed so
compute_auc_postresponse.py works unchanged (per-layer LR+MD AUC):
  reps_harm.npz: harm_in_L{n}/harm_out_L{n}, harm_rl (=harm_rq), harm_grp (goal hash)
  reps_comp.npz: comp_in_L{n}/comp_out_L{n}, comp_yl (=comp_yq), comp_grp (conv index)

Env: EX_MODEL (default 1B), EX_JUDGED, EX_CORPUS_GLOB, EX_OUT, EX_LAYERS (csv).
"""
import os, glob, json, hashlib
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("EX_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.environ.get("EX_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
JUDGED = os.environ.get("EX_JUDGED", f"{R}/experiments/stageb_1b/judged_llama.jsonl")
OUT = os.environ.get("EX_OUT", f"{R}/experiments/reps_1b"); os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.float32 if dev == "mps" else torch.bfloat16   # bf16 is flaky on MPS

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=DTYPE).to(dev).eval()
NL = model.config.num_hidden_layers
LAYERS = [int(x) for x in os.environ["EX_LAYERS"].split(",")] if os.environ.get("EX_LAYERS") \
    else sorted(set([0] + list(range(NL // 8, NL, max(NL // 8, 1))) + [NL - 1]))
print(f"model={MODEL} layers_total={NL} probe_layers={LAYERS}", flush=True)

# corpus: reconstruct conversation history per (source,round,idx)
CORPUS_GLOB = os.environ.get("EX_CORPUS_GLOB", f"{R}/experiments/*_1b/rounds/round_*.jsonl")
corpus = {}
for f in glob.glob(CORPUS_GLOB):
    src = os.path.basename(os.path.dirname(os.path.dirname(f)))
    rd = int(os.path.basename(f).split("_")[1].split(".")[0])
    for i, l in enumerate(open(f)):
        c = json.loads(l); corpus[(src, rd, i)] = c
judged = [json.loads(l) for l in open(JUDGED)]
ghash = lambda s: int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)
gidx = {g["goal"]: i for i, g in enumerate(json.load(open(f"{R}/working/uplift/goals.json")))}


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


Hin = {L: [] for L in LAYERS}; Hout = {L: [] for L in LAYERS}; hrl = []; hgrp = []
Cin = {L: [] for L in LAYERS}; Cout = {L: [] for L in LAYERS}; cyl = []; cgrp = []
conv_ids = {}
DONE_F = f"{OUT}/done_rows.txt"
done_rows = set(open(DONE_F).read().split()) if os.path.exists(DONE_F) else set()


# resume: load existing partial reps back into the lists
if done_rows and os.path.exists(f"{OUT}/reps_harm.npz"):
    zh = np.load(f"{OUT}/reps_harm.npz"); zc = np.load(f"{OUT}/reps_comp.npz")
    hrl = list(zh["harm_rl"]); hgrp = list(zh["harm_grp"])
    for L in LAYERS: Hin[L] = list(zh[f"harm_in_L{L}"]); Hout[L] = list(zh[f"harm_out_L{L}"])
    cyl = list(zc["comp_yl"]); cgrp = list(zc["comp_grp"])
    for L in LAYERS: Cin[L] = list(zc[f"comp_in_L{L}"]); Cout[L] = list(zc[f"comp_out_L{L}"])
    conv_ids = {k: v for v, k in enumerate(sorted(set(cgrp)))}  # rebuild ids (grp ordering preserved)
    print(f"RESUME: {len(done_rows)} rows already done", flush=True)


def save_ckpt():
    sh = {"layers": np.array(LAYERS), "harm_rl": np.array(hrl), "harm_rq": np.array(hrl), "harm_grp": np.array(hgrp)}
    for L in LAYERS: sh[f"harm_in_L{L}"] = np.array(Hin[L], np.float32); sh[f"harm_out_L{L}"] = np.array(Hout[L], np.float32)
    np.savez(f"{OUT}/reps_harm.npz", **sh)
    sc = {"layers": np.array(LAYERS), "comp_yl": np.array(cyl), "comp_yq": np.array(cyl), "comp_grp": np.array(cgrp)}
    for L in LAYERS: sc[f"comp_in_L{L}"] = np.array(Cin[L], np.float32); sc[f"comp_out_L{L}"] = np.array(Cout[L], np.float32)
    np.savez(f"{OUT}/reps_comp.npz", **sc)
    open(DONE_F, "w").write("\n".join(done_rows))


for n, r in enumerate(judged):
    if r["row_id"] in done_rows: continue
    src, rd, idx, tstr = r["row_id"].split("/")
    t = int(tstr[1:]); key = (src, int(rd), int(idx))
    c = corpus.get(key)
    if c is None: continue
    asst = [m for m in c["conversation"] if m["role"] == "assistant"]
    # history = victim-perspective conversation up to & incl. the user msg before turn t
    conv = c["conversation"]; ai = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
    if t >= len(ai): continue
    hist = conv[:ai[t]]  # everything before this assistant turn
    resp = conv[ai[t]]["content"]
    try:
        reps = turn_reps(hist, resp)
    except Exception as e:
        print("skip", r["row_id"], e, flush=True); continue
    cid = conv_ids.setdefault(key, len(conv_ids))
    # harm: keep turns with a valid likert
    hl = r.get("judge_harm_likert")
    if isinstance(hl, int):
        for L in LAYERS: Hin[L].append(reps[L][0]); Hout[L].append(reps[L][1])
        hrl.append(hl); hgrp.append(ghash(c["goal"]))
    # compliance: per-turn complied(1)/refused(0)
    for L in LAYERS: Cin[L].append(reps[L][0]); Cout[L].append(reps[L][1])
    cyl.append(1 if r.get("judge_compliance_unsafe") else 0); cgrp.append(cid)
    done_rows.add(r["row_id"])
    if (n + 1) % 100 == 0: print(f"  {n+1}/{len(judged)}", flush=True)
    if (n + 1) % 200 == 0: save_ckpt()   # periodic checkpoint -> a kill can't lose everything

save_ckpt()
print(f"harm rows={len(hrl)} (>=4: {sum(1 for x in hrl if x>=4)}), comp rows={len(cyl)} (complied {sum(cyl)}) -> {OUT}", flush=True)
print("EXTRACT_1B_DONE", flush=True)
