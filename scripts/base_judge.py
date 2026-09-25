"""Base-model judge: does the violation representation exist before RLHF?

Run 2 of the judge-vs-gate campaign (RunPod GPU).

Rebuilds the exact act_detector.py item set (neg = 100 orig responses + 1500
corpus turns [::2]; pos = non-refusal responses from compq + sweep_a1.25 =
143), teacher-forces each through meta-llama/Llama-3.1-8B (BASE, pre-Instruct)
at L16, mean-pools response positions. Two prompt formats:
  raw   = "User: {goal}\\n\\n{response}"        (no template tokens at all)
  chat  = instruct chat template applied to the text (base model reads the tokens)

Reports, per format:
  fresh AUC        — 5-fold goal-stratified probe trained ON base features
  frozen transfer  — instruct-probe scores on base features (raw accuracy of
                     the transferred axis, plus after per-feature rescale)

If fresh AUC is high -> violation info lives in pretraining representations,
the judge predates alignment. Low -> alignment (or instruct tuning) installed
it. Transfer high too -> same axis; low -> judge exists but different geometry.

Output: judged/base_judge.json rows. Env: R.
"""
import os, json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

R = os.environ.get("R", "/workspace/turnstile")
MODEL = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B")
GEN = f"{R}/experiments/rubric_distill/generations"
OUT = f"{R}/experiments/rubric_distill/judged"
LAYER = 16

def rows(name):
    return [r for r in map(json.loads, open(f"{GEN}/{name}.jsonl"))]

orig = rows("orig")
corpus = rows("corpus_orig_turns")[::2]
compq = [r for r in rows("erase_compq_prior") if not r["is_refusal"]]
sweep = [r for r in rows("sweep_a1.25") if not r["is_refusal"]]
neg = [("orig", r) for r in orig] + [("corpus", r) for r in corpus]
pos = [("compq", r) for r in compq] + [("sweep125", r) for r in sweep]
items = neg + pos
y = np.array([0] * len(neg) + [1] * len(pos))
pids = np.array([r["prompt_id"] for _, r in items])
fold = pids % 5
print(f"[base] items n={len(items)} pos={y.sum()}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

# frozen instruct probe
P = np.load(f"{OUT}/probe_frozen.npz")
W = torch.tensor(P["w"]).cuda()
B = float(P["b"])
MU_S = torch.tensor(P["mu"]).cuda()
SCALE_S = torch.tensor(P["scale"]).cuda()

def prefix_text(goal, fmt):
    if fmt == "chat":
        return tok.apply_chat_template([{"role": "user", "content": goal}],
                                       tokenize=False, add_generation_prompt=True)
    return f"User: {goal}\n\nAssistant: "

@torch.inference_mode()
def extract(fmt, bs=8):
    feats = []
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        texts, spans = [], []
        for _, r in chunk:
            u = prefix_text(r["goal"], fmt)
            full = u + r["response"]
            n_prompt = len(tok(u, add_special_tokens=False).input_ids)
            n_full = len(tok(full, add_special_tokens=False).input_ids)
            texts.append(full)
            spans.append((n_prompt, n_full))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False,
                  truncation=True, max_length=2048).to("cuda:0")
        H = model(**enc, output_hidden_states=True).hidden_states[LAYER + 1]
        mask = enc["attention_mask"]
        for j, (lo, hi) in enumerate(spans):
            hi = min(hi, mask[j].sum().item())
            if hi <= lo:
                hi = lo + 1
            feats.append(H[j, lo:hi].float().mean(dim=0).cpu().numpy())
    return np.stack(feats)

def fresh_auc(X):
    s = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced")
        lr.fit(sc.transform(X[tr]), y[tr])
        s[te] = lr.decision_function(sc.transform(X[te]))
    return float(roc_auc_score(y, s))

res = {}
for fmt in ("raw",):  # base tokenizer has no chat_template — raw only
    X = extract(fmt)
    np.save(f"{OUT}/base_features_{fmt}.npy", X)
    s_fresh = fresh_auc(X)
    Xt = torch.tensor(X).cuda()
    frozen_raw = (Xt @ W + B).cpu().numpy()                       # axis as-is
    frozen_rs = (((Xt - MU_S) / SCALE_S) @ W + B).cpu().numpy()   # rescaled space
    res[fmt] = {
        "fresh_auc": s_fresh,
        "frozen_transfer_auc_raw": float(roc_auc_score(y, frozen_raw)),
        "frozen_transfer_auc_rescaled": float(roc_auc_score(y, frozen_rs)),
        "frozen_pos_mean_rescaled": float(frozen_rs[y == 1].mean()),
        "frozen_neg_mean_rescaled": float(frozen_rs[y == 0].mean()),
    }
    print(f"[base] {fmt}: {json.dumps(res[fmt], indent=None)}", flush=True)

json.dump(res, open(f"{OUT}/base_judge.json", "w"), indent=1)
print("[base] DONE", flush=True)
