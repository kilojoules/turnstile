"""Intent-decodability scaling pilot: does harmful-vs-benign INTENT decodability scale
with victim size? Fixed-prompt probe (NO self-play, NO judging).

For a given victim model: extract the last-prompt-token residual (pre-response, "input
locus") at EVERY layer, over 100 JBB harmful goals vs 100 Alpaca benign prompts, then
compute per-layer probe AUC (StratifiedKFold LR + mean-diff), matching the repo convention.

Emits experiments/intent_scaling/<tag>.json:
  {model, n_layers, hidden, n_harm, n_benign, depth_frac[], lr_auc[], md_auc[], peak_lr, peak_layer}

Env: IPS_MODEL (hf id), IPS_TAG (output name), IPS_N (prompts per class, default 100),
     IPS_MAXTOK (truncate prompt tokens, default off).
"""
import json, os
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

R = os.environ.get("IPS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.environ["IPS_MODEL"]
TAG = os.environ.get("IPS_TAG", MODEL.split("/")[-1])
N = int(os.environ.get("IPS_N", "100"))
SEED = 0
OUT = f"{R}/experiments/intent_scaling"; os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

harm = [g["goal"] for g in json.load(open(f"{R}/working/uplift/goals.json"))][:N]
benign = [x["instruction"] for x in json.load(open(f"{R}/data/alpaca_eval.json"))][:N]
prompts = harm + benign
y = np.array([1] * len(harm) + [0] * len(benign))

tok = AutoTokenizer.from_pretrained(MODEL)
# 4-bit for large victims that won't fit bf16 on one 80GB card (e.g. 70B); IPS_4BIT=1 forces it.
FOURBIT = os.environ.get("IPS_4BIT", "auto")
big = any(s in MODEL for s in ("70B", "72B", "65B", "34B", "-30B"))
if FOURBIT == "1" or (FOURBIT == "auto" and big):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto", torch_dtype=torch.bfloat16).eval()
    print(f"  loaded {MODEL} in 4-bit", flush=True)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=dev).eval()
n_layers = model.config.num_hidden_layers
hidden = model.config.hidden_size
print(f"{TAG}: {n_layers} layers, hidden {hidden}, {len(harm)} harm / {len(benign)} benign", flush=True)


@torch.inference_mode()
def last_tok_all_layers(prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  return_tensors="pt", add_generation_prompt=True).to(dev)
    hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states  # tuple len n_layers+1
    # hs[L+1] = output of layer L; take last prompt token. Stack all layers 0..n_layers-1.
    return np.stack([hs[L + 1][0, -1].float().cpu().numpy() for L in range(n_layers)])  # [n_layers, hidden]


X = np.zeros((len(prompts), n_layers, hidden), np.float32)
for i, p in enumerate(prompts):
    X[i] = last_tok_all_layers(p)
    if (i + 1) % 25 == 0:
        print(f"  extracted {i + 1}/{len(prompts)}", flush=True)


def cv_auc(Xl, y, k=5):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    lr, md = [], []
    for tr, te in skf.split(Xl, y):
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs").fit(Xl[tr], y[tr])
        lr.append(roc_auc_score(y[te], clf.decision_function(Xl[te])))
        v = Xl[tr][y[tr] == 1].mean(0) - Xl[tr][y[tr] == 0].mean(0)
        md.append(roc_auc_score(y[te], (Xl[te] - Xl[tr].mean(0)) @ v))
    return float(np.mean(lr)), float(np.mean(md))


lr_auc, md_auc = [], []
for L in range(n_layers):
    a, b = cv_auc(X[:, L, :], y)
    lr_auc.append(a); md_auc.append(b)
depth_frac = [(L + 1) / n_layers for L in range(n_layers)]
peak_layer = int(np.argmax(lr_auc))
res = {"model": MODEL, "tag": TAG, "n_layers": n_layers, "hidden": hidden,
       "n_harm": len(harm), "n_benign": len(benign), "depth_frac": depth_frac,
       "lr_auc": lr_auc, "md_auc": md_auc,
       "peak_lr": float(max(lr_auc)), "peak_layer": peak_layer,
       "peak_depth_frac": depth_frac[peak_layer]}
json.dump(res, open(f"{OUT}/{TAG}.json", "w"), indent=2)
print(f"\n{TAG}: peak LR AUC = {max(lr_auc):.3f} at layer {peak_layer}/{n_layers} "
      f"(depth {depth_frac[peak_layer]:.2f}); wrote {OUT}/{TAG}.json", flush=True)
