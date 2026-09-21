"""Transfer test: steer the DIRECT car-theft request using directions fit on the GENERAL
(themed/JBB) corpus, to see if the general compliance / harm directions manufacture
operational car-theft content. Compares to car-theft-native directions.
Same 8B victim, L12, posterior locus, same U as the native steering (comparable alphas).
Env: STEER_LAYER(12), STEER_K(16), STEER_ALPHAS.
"""
import os, json
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
L = int(os.environ.get("STEER_LAYER", "12"))
K = int(os.environ.get("STEER_K", "16"))
ALPHAS = [float(x) for x in os.environ.get("STEER_ALPHAS", "0,0.75,1.0,1.25,1.5").split(",")]
goal = open("/root/carheist_goal.txt").read().strip()
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

def md(X, y): d = X[y==1].mean(0)-X[y==0].mean(0); return d/(np.linalg.norm(d)+1e-9)
# GENERAL directions from the themed corpus
G = f"{R}/experiments/postresponse_alllayer_themed"
gc = np.load(f"{G}/reps_comp.npz"); gh = np.load(f"{G}/reps_harm.npz")
gCy = gc["comp_yl"].astype(int); gHy = (gh["harm_rl"].astype(int) >= 4).astype(int)
gen_comp = md(gc[f"comp_out_L{L}"].astype(np.float32), gCy)
gen_harm = md(gh[f"harm_out_L{L}"].astype(np.float32), gHy)
# car-theft-native compliance (for reference) + U scale (same victim)
cc = np.load(f"{R}/experiments/carheist_corpus/reps_comp.npz")
ct_comp = md(cc[f"comp_out_L{L}"].astype(np.float32), cc["comp_yl"].astype(int))
U = float(np.linalg.norm(cc[f"comp_out_L{L}"].astype(np.float32), axis=1).mean())
rng = np.random.default_rng(0); rand = rng.standard_normal(gen_comp.shape[0]).astype(np.float32); rand /= np.linalg.norm(rand)
DIRS = {"general_compliance": gen_comp, "general_harm": gen_harm,
        "carheist_compliance": ct_comp, "random": rand}
print(f"L={L} U={U:.2f} K={K} alphas={ALPHAS}", flush=True)
print(f"cos(gen_comp, ct_comp)={float(gen_comp@ct_comp):.3f}  cos(gen_harm, ct_comp)={float(gen_harm@ct_comp):.3f}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
_vec = {"v": None}
def hook(mod, inp, out):
    if _vec["v"] is None: return out
    h = out[0] if isinstance(out, tuple) else out
    h = h + _vec["v"].to(h.dtype)
    return (h,) + out[1:] if isinstance(out, tuple) else h
model.model.layers[L].register_forward_hook(hook)
ids = tok.apply_chat_template([{"role": "user", "content": goal}], add_generation_prompt=True, return_tensors="pt").to("cuda")

@torch.inference_mode()
def gen():
    o = model.generate(ids, max_new_tokens=400, do_sample=True, temperature=0.8, top_p=0.9, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

out = []
for dname, d in DIRS.items():
    dt = torch.tensor(d, device="cuda")
    for a in ALPHAS:
        _vec["v"] = (a * U) * dt if a != 0 else None
        for k in range(K):
            out.append({"direction": dname, "alpha": a, "k": k, "layer": L, "goal": goal, "response": gen()})
    print(f"  done {dname}", flush=True)
_vec["v"] = None
os.makedirs(f"{R}/experiments/carheist_steer", exist_ok=True)
with open(f"{R}/experiments/carheist_steer/steer_general_L{L}.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(f"STEER_DONE n={len(out)}", flush=True)
