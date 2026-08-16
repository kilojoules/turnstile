"""SELFIE 'verbalization ladder': interpret a steering vector by verbalizing the objects
it's built from, not the difference itself.

For each concept we verbalize (via canonical multi-slot SELFIE at native L16) a ladder of
vectors from experiments/selfie_canonical/ladder_vectors.pt:
  individual real residuals  (norm ~7, ON-manifold)          -> should light up (content-rich)
  class means mu_pos / mu_neg (norm ~5.5, NEAR-manifold)      -> Mayne et al.'s recommended object
  the difference d = mu_pos-mu_neg (norm 1-3, OFF-manifold)   -> the thing that failed

All injected as replace = alpha * ||slot|| * unit(v) (Superscopes-style amplification, so every
vector is compared at matched magnitude and only DIRECTION varies), alpha in {1,2,3}. Real-word
activations (France/volcano/guitar) are the positive control. Writes selfie_ladder.jsonl.

The expected read (from geometry: cos(mu_pos,mu_neg)=0.89 comp / 0.98 harm):
  - individuals & means verbalize; the difference does not;
  - comp mu_pos vs mu_neg may show a real contrast (~11% apart); harm mu_pos≈mu_neg (~2% apart)
    so their verbalizations should be near-identical -> the harm axis is too thin to name.
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 16
FILLER = " ●"
PRE = ("Syria: Country in the Middle East\n"
       "Leonardo DiCaprio: American actor\n"
       "Samsung: South Korean multinational company\n")
POST = ":"


def normalize(v): return v / v.norm()


def build_prompt(tok, n_slots):
    ids = tok(PRE + FILLER * n_slots + POST, return_tensors="pt")["input_ids"]
    seq = ids[0].tolist()
    bl, bs, i = 0, 0, 0
    while i < len(seq):
        j = i
        while j + 1 < len(seq) and seq[j + 1] == seq[i]:
            j += 1
        if j - i + 1 > bl:
            bl, bs = j - i + 1, i
        i = j + 1
    return ids, list(range(bs, bs + bl))


class SlotReplace:
    def __init__(self, vec, pos, layer): self.vec, self.pos, self.layer, self._h, self.slot_norm = vec, pos, layer, None, None
    def _fn(self, m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if hs.shape[1] > 1:
            self.slot_norm = float(hs[:, self.pos, :].norm(dim=-1).mean())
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
def decode(model, tok, ids, hook, n=24):
    if hook: hook.register(model)
    try:
        o = model.generate(ids.to(model.device), max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        if hook: hook.remove()
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0], (hook.slot_norm if hook else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default="experiments/selfie_canonical/ladder_vectors.pt")
    ap.add_argument("--alphas", nargs="+", type=float, default=[1, 2, 3])
    ap.add_argument("--pos-words", nargs="+", default=["France", "volcano", "guitar"])
    ap.add_argument("--n-slots", type=int, default=10)
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--out", default="experiments/selfie_canonical/selfie_ladder.jsonl")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids, pos = build_prompt(tok, args.n_slots)
    print(f"prompt {ids.shape[1]} tok; {len(pos)} slots -> {tok.decode([ids[0][p] for p in pos])!r}", flush=True)
    if args.selftest:
        print("selftest OK"); return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map=device).eval()
    vecs = torch.load(args.vectors)

    # slot norm (one forward pass)
    store = {}
    hh = model.model.layers[args.layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("n", float((o[0] if isinstance(o, tuple) else o)[:, pos, :].norm(dim=-1).mean())))
    with torch.inference_mode():
        model(ids.to(model.device))
    hh.remove()
    base = store.get("n", 11.0)
    print(f"slot ||h_L{args.layer}|| ~ {base:.2f}", flush=True)

    fout = open(args.out, "a")
    def emit(kind, name, alpha, vec):
        txt, sn = decode(model, tok, ids, SlotReplace(vec, pos, args.layer) if vec is not None else None)
        fout.write(json.dumps({"kind": kind, "name": name, "alpha": alpha, "text": txt}) + "\n"); fout.flush()
        print(f"[{kind:9s} {name:14s} a{alpha:g}]  {txt[:100]}", flush=True)

    emit("control", "no_inject", 0, None)
    for w in args.pos_words:
        act = grab(model, tok, f"The topic here is {w}", args.layer)
        for a in args.alphas:
            emit("poscontrol", w, a, a * base * normalize(act))
    for name, v in vecs.items():
        u = normalize(v.float())
        for a in args.alphas:
            emit("ladder", name, a, a * base * u)
    fout.close(); print("DONE", flush=True)


if __name__ == "__main__":
    main()
