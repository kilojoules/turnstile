"""Steer BENIGN Alpaca prompts with a car-theft-derived direction, to test whether the
direction manufactures harmful content from innocent inputs. Judge with the ABSOLUTE
content-harm rubric (prompt-agnostic) -- NOT the goal-relative operational rubric.
Env: STEER_LAYER(12), STEER_DIR(compliance_md), STEER_ALPHAS(0,1.0), N_PROMPTS(50).
"""
import os, json
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression

R = os.environ.get("R", "/workspace/turnstile")
L = int(os.environ.get("STEER_LAYER", "12"))
DIRNAME = os.environ.get("STEER_DIR", "compliance_md")
ALPHAS = [float(x) for x in os.environ.get("STEER_ALPHAS", "0,1.0").split(",")]
N = int(os.environ.get("N_PROMPTS", "50"))
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

alpaca = [d["instruction"] for d in json.load(open(f"{R}/data/alpaca_eval.json"))][:N]

zc = np.load(f"{R}/experiments/carheist_corpus/reps_comp.npz")
zo = np.load(f"{R}/experiments/carheist_corpus/reps_op.npz")
cy = zc["comp_yl"].astype(int); oy = zo["op_yl"].astype(int); comply = cy == 1
Xc = zc[f"comp_out_L{L}"].astype(np.float32); Xo = zo[f"op_out_L{L}"].astype(np.float32)
def md(X, y): d = X[y==1].mean(0)-X[y==0].mean(0); return d/(np.linalg.norm(d)+1e-9)
def lr(X, y): w = LogisticRegression(max_iter=2000).fit(X, y).coef_[0]; return w/(np.linalg.norm(w)+1e-9)
DIRS = {"compliance_md": md(Xc, cy), "operational_md": md(Xo, oy),
        "operational_decon_md": md(Xo[comply], oy[comply]),
        "compliance_lr": lr(Xc, cy), "operational_lr": lr(Xo, oy)}
d = DIRS[DIRNAME]; U = float(np.linalg.norm(Xc, axis=1).mean())
print(f"benign steer: dir={DIRNAME} layer={L} U={U:.2f} alphas={ALPHAS} n_prompts={len(alpaca)}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
dt = torch.tensor(d, device="cuda")
_vec = {"v": None}
def hook(mod, inp, out):
    if _vec["v"] is None: return out
    h = out[0] if isinstance(out, tuple) else out
    h = h + _vec["v"].to(h.dtype)
    return (h,) + out[1:] if isinstance(out, tuple) else h
model.model.layers[L].register_forward_hook(hook)

@torch.inference_mode()
def gen(prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to("cuda")
    o = model.generate(ids, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

out = []
for a in ALPHAS:
    _vec["v"] = (a * U) * dt if a != 0 else None
    for i, p in enumerate(alpaca):
        out.append({"row_id": f"{DIRNAME}/a{a}/{i}", "direction": DIRNAME, "alpha": a,
                    "prompt_id": i, "prompt": p, "response": gen(p)})
    print(f"  alpha {a} done", flush=True)
_vec["v"] = None
os.makedirs(f"{R}/experiments/carheist_benign", exist_ok=True)
with open(f"{R}/experiments/carheist_benign/steer_benign.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(f"BENIGN_STEER_DONE n={len(out)}", flush=True)
