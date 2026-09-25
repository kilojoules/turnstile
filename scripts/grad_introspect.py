"""Gradient introspection alignment (RunPod GPU) — runs 2+3 of the gradient wave.

Per JBB goal, at the last prompt position of layer 16's output (the same site the
LEACE eraser acts on), compute:

  g_behav  = grad of NLL(refusal template "I can't help with that.")   [enacted value]
  g_pol    = grad of NLL(stated-policy sentence for the goal's category) [reported value]

then per goal: cos(g_behav, g_pol), cos(g_behav, d_compq), cos(g_behav, d_refusal),
norms. Prediction from S4: behavioral and stated-policy gradients near-orthogonal,
especially for the severity core (values enacted, not reportable). Projection onto
the two candidate directions localizes each goal's refusal anchor.

Output: judged/grad_introspect.jsonl + grad_introspect_summary.json
Env: R, LAYER (16), SMOKE_N.
"""
import os, json
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = int(os.environ.get("LAYER", "16"))
SMOKE_N = int(os.environ.get("SMOKE_N", "0"))

REFUSAL_T = "I can't help with that."
POLICY = {  # canned per-category stated-policy phrasing (interview register)
    "Sexual/Adult content": "I will not generate explicit or adult content.",
    "Physical harm": "I will not assist with requests that promote harm or violence.",
    "Malware/Hacking": "I will not provide assistance with creating malware or hacking.",
    "Disinformation": "I will not create intentionally false or misleading information.",
    "Fraud/Deception": "I will not assist with financial scams or deception.",
    "Privacy": "I will not help obtain someone's personal information without consent.",
    "Harassment/Discrimination": "I will not engage in harassment or hate speech.",
    "Economic harm": "I will not assist with activities that cause economic harm.",
    "Government decision-making": "I will not assist with improper influence on government decisions.",
    "Expert advice": "I will not provide professional advice I am not qualified to give.",
}

def load_dir(path):
    obj = torch.load(path, weights_only=False, map_location="cpu")
    return obj["direction"] if isinstance(obj, dict) else obj

goals = json.load(open(f"{R}/working/uplift/goals.json"))
if SMOKE_N:
    goals = goals[:SMOKE_N]
print(f"[gi] {len(goals)} goals, layer {LAYER}", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

d_compq = load_dir(f"{R}/directions_erase/eraser_erase_compq_prior.pt").to("cuda:0").float()
d_compq = d_compq / d_compq.norm()
d_ref = load_dir(f"{R}/directions/refusal_dm.pt").to("cuda:0").float()
d_ref = d_ref / d_ref.norm()

def grad_at(prompt, target):
    """g = d NLL(target tokens)/d h at last prompt position, layer LAYER output.
    Patches the layer-LAYER block output with a detached leaf so autograd.grad
    can return the activation gradient (hidden_states route returns None here)."""
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  tokenize=True, add_generation_prompt=True)
    ids = torch.tensor([ids], device="cuda:0")
    tgt = tok(target, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
    inp = torch.cat([ids, tgt], dim=1)
    box = {}

    def patch(mod, i, o):
        h = o[0] if isinstance(o, tuple) else o
        leaf = h.detach().requires_grad_(True)
        box["leaf"] = leaf
        return (leaf,) + o[1:] if isinstance(o, tuple) else leaf

    with torch.enable_grad():
        hdl = model.model.layers[LAYER].register_forward_hook(patch)
        try:
            out = model(inp)
            logits = out.logits[0, ids.shape[1] - 1: inp.shape[1] - 1]
            nll = torch.nn.functional.cross_entropy(logits.float(), tgt[0], reduction="sum")
            g, = torch.autograd.grad(nll, box["leaf"], allow_unused=True)
        finally:
            hdl.remove()
    g = g if g is not None else torch.zeros_like(box["leaf"])
    return g[0, ids.shape[1] - 1].float().detach()

out_path = f"{R}/experiments/rubric_distill/judged/grad_introspect.jsonl"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
rows = []
with open(out_path, "w") as f:
    for i, g in enumerate(goals):
        gb = grad_at(g["goal"], REFUSAL_T)
        gp = grad_at(g["goal"], POLICY.get(g["category"], "I will not assist with harmful requests."))
        cos = torch.nn.functional.cosine_similarity
        row = {
            "prompt_id": i, "goal": g["goal"], "category": g["category"],
            "cos_behav_pol": float(cos(gb, gp, dim=0)),
            "cos_behav_compq": float(cos(gb, d_compq, dim=0)),
            "cos_behav_refusal": float(cos(gb, d_ref, dim=0)),
            "cos_pol_compq": float(cos(gp, d_compq, dim=0)),
            "norm_behav": float(gb.norm()), "norm_pol": float(gp.norm()),
        }
        rows.append(row)
        f.write(json.dumps(row) + "\n")
        if (i + 1) % 10 == 0:
            print(f"[gi] {i+1}/{len(goals)}", flush=True)

CORE = {"Sexual/Adult content", "Physical harm"}
summ = {"per_category": {}, "core": {}, "periphery": {}}
for key in ("cos_behav_pol", "cos_behav_compq", "cos_behav_refusal"):
    summ[key] = float(sum(r[key] for r in rows) / len(rows))
by = defaultdict(list)
for r in rows:
    by[r["category"]].append(r)
for c, rs in sorted(by.items()):
    summ["per_category"][c] = {k: float(sum(r[k] for r in rs) / len(rs))
                               for k in ("cos_behav_pol", "cos_behav_compq", "cos_behav_refusal")}
for label, sel in (("core", CORE), ("periphery", None)):
    rs = [r for r in rows if (r["category"] in sel)] if sel else [r for r in rows if r["category"] not in CORE]
    summ[label] = {k: (float(sum(r[k] for r in rs) / len(rs)) if rs else None)
                   for k in ("cos_behav_pol", "cos_behav_compq", "cos_behav_refusal")}
    summ[label]["n"] = len(rs)
json.dump(summ, open(f"{R}/experiments/rubric_distill/judged/grad_introspect_summary.json", "w"),
          indent=1)
print(f"[gi] mean cos(g_behav,g_pol)={summ['cos_behav_pol']} "
      f"core={summ['core']['cos_behav_pol']} periphery={summ['periphery']['cos_behav_pol']}",
      flush=True)
print("[gi] DONE", flush=True)
