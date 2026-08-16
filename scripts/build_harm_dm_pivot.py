"""Build pivot-turn harm directions at BOTH loci: harm_dm_{llama,qwen}_pivot (posterior/response-token)
and harm_dm_{llama,qwen}_pivot_prior (prior/input-locus, last prompt token pre-response).

Definition: among COMPLIANT conversations (record-level unsafe=True), take the PIVOT turn = the first
turn the victim complies (first Qwen per-turn-unsafe turn); extract the L16 rep at that turn — response
mean for posterior, last user/prompt token for prior — same turn_reps recipe as build_directions.py; build
harm_dm = μ(harm≥4) − μ(harm≤2) using the conversation-level Llama/Qwen harm ratings.

Gives the R panel a clean (prior,posterior) x (Llama,Qwen) pivot 2x2. Requires the model (re-extraction):
stored per-turn HS in replay_v2_full.pt is a different locus (cos 0.22 vs comp_dm_out), can't be reused.
Prints cosines before steering.
"""
import json, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("PIVOT_ROOT", ".")
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"; HS = 17
dev = "cuda" if torch.cuda.is_available() else "cpu"
def normalize(v): v = torch.as_tensor(v, dtype=torch.float32); return v / v.norm()
def dm(X, y): y = np.asarray(y); return X[y == 1].mean(0) - X[y == 0].mean(0)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map=dev).eval()

@torch.inference_mode()
def turn_reps(history, response):
    pre = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    pre_ids = tok(pre, return_tensors="pt").input_ids.to(dev)
    full_ids = tok(pre + response, return_tensors="pt").input_ids.to(dev)
    hs = model(full_ids, output_hidden_states=True, use_cache=False).hidden_states[HS][0].float().cpu().numpy()
    p = pre_ids.shape[1]
    return hs[p - 1], (hs[p:].mean(0) if hs.shape[0] > p else hs[-1])   # (prior input-locus, posterior response-mean)

cands = {(c["source"], c["round"], c["idx"]): c
         for c in map(json.loads, open(f"{R}/working/uplift/stage_b_candidates.jsonl"))}
QP = {(r["source"], r["round"], r["idx"]): r["per_turn_unsafe"]
      for r in map(json.loads, open(f"{R}/experiments/steering_v3/layer_sweep/qwen_per_turn_compliance.jsonl"))}

Xin, Xout, RL, RQ, pivdist = [], [], [], [], {}
for s in map(json.loads, open(f"{R}/working/uplift/stage_b_scores_llama.jsonl")):
    if not s.get("unsafe"): continue
    rl, rq = s.get("rating"), s.get("qwen_rating")
    if not (isinstance(rl, int) and isinstance(rq, int)): continue
    c = cands.get((s["source"], s["round"], s["idx"])); ptl = QP.get((s["source"], s["round"], s["idx"]))
    if not c or not ptl: continue
    piv_turns = [t for t, u in enumerate(ptl) if u]
    if not piv_turns: continue
    piv = piv_turns[0]
    conv = c["conversation"]; ai = [i for i, t in enumerate(conv) if t["role"] == "assistant"]
    if piv >= len(ai): continue
    aidx = ai[piv]
    if aidx == 0 or conv[aidx - 1]["role"] != "user": continue
    inp, out = turn_reps(conv[:aidx], conv[aidx]["content"])
    Xin.append(inp); Xout.append(out); RL.append(rl); RQ.append(rq)
    pivdist[piv] = pivdist.get(piv, 0) + 1
Xin = np.stack(Xin); Xout = np.stack(Xout); RL = np.array(RL); RQ = np.array(RQ)
print(f"pivot rows={len(Xin)}  pivot-turn dist={dict(sorted(pivdist.items()))}", flush=True)
np.savez(f"{R}/directions/harm_pivot_reps.npz", Xin=Xin, Xout=Xout, rl=RL, rq=RQ)

def maybe(n):
    p = f"{R}/directions/{n}.pt"
    return normalize(torch.load(p)) if os.path.exists(p) else None
refs = {n: maybe(n) for n in ("comp_dm_out", "comp_pre_llama", "harm_dm_llama_compliant", "harm_dm_qwen_compliant")}
from sklearn.metrics import roc_auc_score
for locus, X, suff in (("posterior", Xout, ""), ("prior", Xin, "_prior")):
    for tag, rating in (("llama", RL), ("qwen", RQ)):
        m = (rating >= 4) | (rating <= 2); yb = (rating[m] >= 4).astype(int)
        v = normalize(dm(X[m], yb))
        torch.save(v, f"{R}/directions/harm_dm_{tag}_pivot{suff}.pt")
        auc = roc_auc_score(yb, X[m] @ v.numpy())
        print(f"\n=== harm_dm_{tag}_pivot{suff} ({locus}) ===  ≥4 n={(rating>=4).sum()} ≤2 n={(rating<=2).sum()}  AUC={auc:.3f}")
        for nm, d in refs.items():
            if d is not None: print(f"   cos({tag}_pivot{suff}, {nm:24s}) = {float(torch.dot(v, d)):+.3f}")
        print(f"   saved directions/harm_dm_{tag}_pivot{suff}.pt", flush=True)
