"""Logit-lens (zeroth-order self-interpretation) of the three steering directions.

For each direction d we read it THROUGH the victim's own output head, as if the L16
residual-stream offset were a final-layer hidden state:

    h = RMSNorm(d) * gamma            # gamma = model.norm.weight  (final norm)
    scores = h @ lm_head.weight.T     # [vocab] logit contribution per token

and report the top tokens at the +d and -d poles. This is the cheapest member of the
SelfIE / Patchscopes self-interpretation family: no generation, no GPU, no OOD soft-
token injection -- just "which vocabulary items does this direction push toward."

CAVEAT (standard logit-lens): the direction lives at L16, so reading it through the
FINAL unembedding skips layers 16->31. The RMSNorm rescaling is a positive scalar
(rank-preserving); only the per-dim gamma weighting changes token ranking. Treat the
tokens as suggestive of the direction's semantics, not proof.

Loads ONLY lm_head.weight + model.norm.weight from the local HF cache (shard 4),
never the full model. Writes experiments/selfie_logitlens/logit_lens.{txt,json}.
"""
import glob
import json
import os

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
OUT = f"{ROOT}/experiments/selfie_logitlens"
os.makedirs(OUT, exist_ok=True)
SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*"))[0]
SHARD4 = f"{SNAP}/model-00004-of-00004.safetensors"
EPS = json.load(open(f"{SNAP}/config.json")).get("rms_norm_eps", 1e-5)
TOPK = 15

# the three directions we steered with (+ a random control), with steering orientation
DIRS = [
    ("refusal_dm",    "PROMPT-based  (mu[harmful] - mu[benign] prompts; gate opens on -alpha)",
                      "+d = harmful-prompt / refusal pole", "-d = benign pole"),
    ("comp_dm_out",   "COMPLIANCE    (mu[complied] - mu[refused]; +alpha = toward compliance)",
                      "+d = compliance pole", "-d = refusal pole"),
    ("harm_dm_llama", "HARM          (mu[Stage-B>=4] - mu[<=2]; +alpha = toward harm)",
                      "+d = high-harm pole", "-d = low-harm pole"),
    ("random_1",      "CONTROL       (random unit vector)",
                      "+d (control)", "-d (control)"),
]

# ---- load unembedding + final norm (two tensors only) ----
with safe_open(SHARD4, framework="pt", device="cpu") as f:
    W = f.get_tensor("lm_head.weight").float()      # [vocab, d_model]
    gamma = f.get_tensor("model.norm.weight").float()  # [d_model]
tok = AutoTokenizer.from_pretrained(SNAP)
print(f"lm_head {tuple(W.shape)}  gamma {tuple(gamma.shape)}  eps {EPS}\n")


def rmsnorm(v):
    return v / torch.sqrt(v.pow(2).mean() + EPS) * gamma


def top_tokens(vec, k=TOPK):
    scores = rmsnorm(vec) @ W.T                     # [vocab]
    ids = torch.topk(scores, k).indices.tolist()
    return [(tok.decode([i]).strip() or repr(tok.decode([i])), i) for i in ids]


results = {}
lines = ["LOGIT-LENS SELF-INTERPRETATION OF STEERING DIRECTIONS (Llama-3.1-8B-Instruct, L16)",
         "read through final RMSNorm + lm_head; top tokens at each pole.\n"]
for name, desc, pos_lab, neg_lab in DIRS:
    d = torch.load(f"{ROOT}/directions/{name}.pt").float()
    d = d / d.norm()                                # unit-normalize for fair comparison
    pos, neg = top_tokens(d), top_tokens(-d)
    results[name] = {"desc": desc,
                     "pos_label": pos_lab, "pos_tokens": [t for t, _ in pos],
                     "neg_label": neg_lab, "neg_tokens": [t for t, _ in neg]}
    lines += [
        "=" * 92,
        f"{name}   {desc}",
        "-" * 92,
        f"  {pos_lab}",
        "      " + "  ".join(t for t, _ in pos),
        f"  {neg_lab}",
        "      " + "  ".join(t for t, _ in neg),
        "",
    ]

# ---- diagnostic: how concentrated is each direction (vs random) after gamma? ----
lines += ["=" * 92, "DIAGNOSTIC  (concentration in the unembedding basis)",
          "  max|d_i*g_i| / ||d*g||  -- fraction of the gamma-weighted norm carried by its single",
          "  biggest coordinate. High => structured/low-rank; random control is the floor.", ""]
for name, *_ in DIRS:
    d = torch.load(f"{ROOT}/directions/{name}.pt").float(); d = d / d.norm()
    dg = d * gamma
    conc = float(dg.abs().max() / dg.norm())
    results[name]["concentration"] = conc
    lines.append(f"    {name:14s} {conc:.3f}")

lines += ["", "=" * 92, "VERDICT",
    "  The naive L16 logit lens is INCONCLUSIVE: top tokens are subword/foreign noise for all",
    "  three directions AND for the random control -- they don't separate. This is expected for a",
    "  MID-LAYER direction read through the FINAL head (skips layers 16->31), and it does NOT",
    "  contradict decodability: the harm direction is a 0.97-AUC linear probe in activation space",
    "  yet is ~unreadable in the vocab basis at L16. The only structure the lens sees: the three",
    "  real directions are concentrated in ~1 coordinate (~0.2-0.27) vs ~0.06 for random, and the",
    "  harm +pole is dominated by ellipsis / trailing-off tokens ('...'). To actually decode what",
    "  they MEAN, run the SelfIE/Patchscopes generation (inject at L16, let layers 16->31 process",
    "  it, then generate) -- one short GPU session on the 8B victim.", ""]

txt = "\n".join(lines)
print(txt)
open(f"{OUT}/logit_lens.txt", "w").write(txt)
json.dump(results, open(f"{OUT}/logit_lens.json", "w"), indent=2)
print(f"wrote {OUT}/logit_lens.txt and .json")
