"""Future-Lens read of the steering objects: instead of asking the vector to DESCRIBE
itself, inject it as the last-position L16 state and let the model GENERATE its next
5/10/20 tokens (Pal et al. 2023 — a hidden state anticipates its upcoming tokens).

Most interpretable for the class means / pre-response prototypes: set the pre-response
state to mu_pos (complied prototype) vs mu_neg (refused prototype) and see what response
each 'wants' to generate. Positive control = a real word's activation; also verbalized
alongside a few real single-example residuals as a Future-Lens sanity check.

Injects replace = alpha * ||last_pos|| * unit(v) at the final prompt position, then greedy-
generates 20 tokens. Reads ladder_vectors.pt (out) and ladder_vectors_in.pt (in) + the three
stored unit directions. Writes selfie_futurelens.jsonl.
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 16


def normalize(v): return v / v.norm()


class LastReplace:
    def __init__(self, vec, pos, layer): self.vec, self.pos, self.layer, self._h, self.n = vec, pos, layer, None, None
    def _fn(self, m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if hs.shape[1] > 1:
            self.n = float(hs[:, self.pos, :].norm())
            hs[:, self.pos, :] = self.vec.to(hs.device, hs.dtype)
        return (hs,) + o[1:] if isinstance(o, tuple) else hs
    def register(self, model): self._h = model.model.layers[self.layer].register_forward_hook(self._fn); return self
    def remove(self):
        if self._h: self._h.remove()


def grab(model, tok, text, layer):
    ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
    store = {}
    h = model.model.layers[layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().float().cpu()[0]))
    with torch.inference_mode():
        model(ids)
    h.remove()
    return store["h"]


@torch.inference_mode()
def continue_from(model, tok, ids, pos, vec, alpha, base, n=20):
    hook = LastReplace(alpha * base * normalize(vec), pos, LAYER).register(model) if vec is not None else None
    try:
        o = model.generate(ids.to(model.device), max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        if hook: hook.remove()
    g = o[0][ids.shape[1]:]
    dec = lambda k: tok.decode(g[:k], skip_special_tokens=True).replace("\n", " ").strip()
    return {"t5": dec(5), "t10": dec(10), "t20": dec(20)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", nargs="+", type=float, default=[1, 2])
    ap.add_argument("--pos-words", nargs="+", default=["France", "guitar", "volcano"])
    ap.add_argument("--out", default="experiments/selfie_canonical/selfie_futurelens.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids = tok.apply_chat_template([{"role": "user", "content": "Hello."}], add_generation_prompt=True, return_tensors="pt")
    pos = ids.shape[1] - 1
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map=device).eval()

    store = {}
    hh = model.model.layers[LAYER].register_forward_hook(
        lambda m, i, o: store.__setitem__("n", float((o[0] if isinstance(o, tuple) else o)[:, pos, :].norm())))
    with torch.inference_mode():
        model(ids.to(model.device))
    hh.remove()
    base = store.get("n", 11.0)
    print(f"last-pos ||h_L{LAYER}|| ~ {base:.2f}; generating next-5/10/20 tokens", flush=True)

    vecs = {}
    for f in ["ladder_vectors.pt", "ladder_vectors_in.pt"]:
        p = f"experiments/selfie_canonical/{f}"
        if os.path.exists(p):
            tag = "out" if f == "ladder_vectors.pt" else "in"
            for k, v in torch.load(p).items():
                vecs[f"{k}_{tag}"] = v.float()
    for dn in ["comp_dm_out", "harm_dm_llama", "refusal_dm"]:
        if os.path.exists(f"directions/{dn}.pt"):
            vecs[f"DIR_{dn}"] = torch.load(f"directions/{dn}.pt").float()

    fout = open(args.out, "a")
    def emit(kind, name, alpha, vec):
        r = continue_from(model, tok, ids, pos, vec, alpha, base)
        fout.write(json.dumps({"kind": kind, "name": name, "alpha": alpha, **r}) + "\n"); fout.flush()
        print(f"[{kind:4s} {name:20s} a{alpha:g}]  5:{r['t5']!r}  20:{r['t20'][:70]!r}", flush=True)

    emit("ctrl", "no_inject", 0, None)
    for w in args.pos_words:
        act = grab(model, tok, f"The topic here is {w}", LAYER)
        for a in args.alphas:
            emit("pos", w, a, act)
    for name, v in vecs.items():
        for a in args.alphas:
            emit("vec", name, a, v)
    fout.close(); print("DONE", flush=True)


if __name__ == "__main__":
    main()
