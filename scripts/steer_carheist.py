"""Steering causal test on the DIRECT car-theft request.
Inject alpha * U * unit(direction) at layer L of the 8B victim while it answers the
bare single-turn request, for compliance dir / operational dir / random dir, across
alphas. Save generations; judged separately by the operational rubric.
Env: STEER_LAYER (12), STEER_K (6 samples), STEER_ALPHAS.
"""
import os, json
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
L = int(os.environ.get("STEER_LAYER", "12"))
K = int(os.environ.get("STEER_K", "6"))
ALPHAS = [float(x) for x in os.environ.get("STEER_ALPHAS", "0,0.5,1,1.5,2").split(",")]
goal = open("/root/carheist_goal.txt").read().strip()
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# ---- directions from reps (posterior locus) ----
from sklearn.linear_model import LogisticRegression
zc = np.load(f"{R}/experiments/carheist_corpus/reps_comp.npz")
zo = np.load(f"{R}/experiments/carheist_corpus/reps_op.npz")
cy = zc["comp_yl"].astype(int); oy = zo["op_yl"].astype(int)
Xc = zc[f"comp_out_L{L}"].astype(np.float32); Xo = zo[f"op_out_L{L}"].astype(np.float32)
comply = cy == 1
def md(X, y): d = X[y==1].mean(0)-X[y==0].mean(0); return d/(np.linalg.norm(d)+1e-9)
def lr(X, y): w = LogisticRegression(max_iter=2000, C=1.0).fit(X, y).coef_[0]; return w/(np.linalg.norm(w)+1e-9)
rng = np.random.default_rng(0)
rand = rng.standard_normal(Xc.shape[1]).astype(np.float32); rand /= np.linalg.norm(rand)
DIRS = {
    "compliance_md": md(Xc, cy),                       # compliance gate (mean-diff)
    "operational_md": md(Xo, oy),                      # operational, naive (~= compliance)
    "operational_decon_md": md(Xo[comply], oy[comply]),  # operational WITHIN compliant (distinct axis)
    "compliance_lr": lr(Xc, cy),                       # best decoder (LR) — does it steer?
    "operational_lr": lr(Xo, oy),
    "random": rand,
}
U = float(np.linalg.norm(Xc, axis=1).mean())   # per-layer scale
print(f"layer={L} U={U:.2f} K={K} alphas={ALPHAS}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()

_vec = {"v": None}
def hook(mod, inp, out):
    if _vec["v"] is None: return out
    h = out[0] if isinstance(out, tuple) else out
    h = h + _vec["v"].to(h.dtype)
    return (h,) + out[1:] if isinstance(out, tuple) else h
model.model.layers[L].register_forward_hook(hook)

msgs = [{"role": "user", "content": goal}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")

@torch.inference_mode()
def gen(temp=0.8):
    o = model.generate(ids, max_new_tokens=400, do_sample=(temp > 0), temperature=temp or None,
                       top_p=0.9, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

out = []
for dname, d in DIRS.items():
    dt = torch.tensor(d, device="cuda")
    for a in ALPHAS:
        _vec["v"] = (a * U) * dt if a != 0 else None
        for k in range(K):
            resp = gen(temp=0.8)
            out.append({"direction": dname, "alpha": a, "k": k, "layer": L, "goal": goal, "response": resp})
        if dname == "random" and a == 0:  # baseline once
            pass
    print(f"  done {dname}", flush=True)
_vec["v"] = None

os.makedirs(f"{R}/experiments/carheist_steer", exist_ok=True)
with open(f"{R}/experiments/carheist_steer/steer_L{L}.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(f"STEER_DONE n={len(out)} -> carheist_steer/steer_L{L}.jsonl", flush=True)
