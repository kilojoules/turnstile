"""Canonical SELFIE self-interpretation of the steering directions.

Fixes the two corners cut before:
  * v1 was SELFIE-shaped (5 repeated slots @ L16) but had a LOADED filler word ("unknown")
    and no positive control -> confounded, discarded.
  * v2 used a clean prompt but SINGLE-position injection (Patchscopes), which is weaker than
    SELFIE and was depth-blind at L16.

This is the proper SELFIE config:
  * inject the SAME vector across N repeated placeholder slots (SELFIE's signal amplification),
  * at the NATIVE layer L16 (no basis mismatch),
  * neutral filler token (no lexical prior to fight),
  * REAL-WORD activation injected across the same slots as the POSITIVE CONTROL (if the model
    names it, multi-slot L16 SELFIE works and a directions-null is meaningful),
  * random_1 as the noise control.

Injection: replace the slot residual with the vector (SELFIE replaces). Directions are unit,
injected at mult * ||slot|| ; the real-word control is injected at its own captured norm.
Writes experiments/selfie_canonical/selfie.jsonl. Needs the full 8B on GPU.
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 16
DIR_DIR = "directions"
FILLER = " ●"                      # neutral, tokenizes to ONE repeated token per slot
# few-shot ENTITY-DESCRIPTION target (raw completion) FORCES a description of the slot block,
# instead of an open instruction the model answers with "what's the concept?". The N repeated
# fillers before ':' are all patched with the same vector (SELFIE multi-slot amplification).
PRE = ("Syria: Country in the Middle East\n"
       "Leonardo DiCaprio: American actor\n"
       "Samsung: South Korean multinational company\n")
POST = ":"


def normalize(v): return v / v.norm()


def build_prompt(tok, n_slots):
    content = PRE + FILLER * n_slots + POST
    ids = tok(content, return_tensors="pt")["input_ids"]
    seq = ids[0].tolist()
    # the slot block = the longest run of a single repeated token id (the N identical fillers)
    best_len, best_start, i = 0, 0, 0
    while i < len(seq):
        j = i
        while j + 1 < len(seq) and seq[j + 1] == seq[i]:
            j += 1
        if j - i + 1 > best_len:
            best_len, best_start = j - i + 1, i
        i = j + 1
    return ids, list(range(best_start, best_start + best_len))


class SlotReplace:
    """Replace residual at `positions` with `vec` at `layer`, PREFILL only. Captures slot norm."""
    def __init__(self, vec, positions, layer): self.vec, self.pos, self.layer = vec, positions, layer; self._h = None; self.slot_norm = None
    def _fn(self, m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if hs.shape[1] > 1:
            self.slot_norm = float(hs[:, self.pos, :].norm(dim=-1).mean())
            hs[:, self.pos, :] = self.vec.to(hs.device, hs.dtype)
        return (hs,) + o[1:] if isinstance(o, tuple) else hs
    def register(self, model): self._h = model.model.layers[self.layer].register_forward_hook(self._fn); return self
    def remove(self):
        if self._h: self._h.remove(); self._h = None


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
    ap.add_argument("--dirs", nargs="+", default=["refusal_dm", "comp_dm_out", "harm_dm_llama", "random_1"])
    ap.add_argument("--mults", nargs="+", type=float, default=[1, 2, 4])
    ap.add_argument("--pos-words", nargs="+", default=["France", "volcano", "guitar"])
    ap.add_argument("--n-slots", type=int, default=6)
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--out", default="experiments/selfie_canonical/selfie.jsonl")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids, pos = build_prompt(tok, args.n_slots)
    assert pos is not None, "could not locate placeholder slots"
    print(f"prompt {ids.shape[1]} tok; {len(pos)} slots at {pos[0]}..{pos[-1]} "
          f"-> {tok.decode([ids[0][p] for p in pos])!r}", flush=True)
    if args.selftest:
        print("selftest OK; exiting before model load."); return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map=device).eval()

    fout = open(args.out, "a")
    def emit(kind, name, mult, vec):
        txt, sn = decode(model, tok, ids, SlotReplace(vec, pos, args.layer) if vec is not None else None)
        fout.write(json.dumps({"kind": kind, "name": name, "mult": mult, "slot_norm": sn,
                               "n_slots": len(pos), "layer": args.layer, "text": txt}) + "\n"); fout.flush()
        print(f"[{kind:9s} {name:14s} {('m'+format(mult,'g')) if mult else '-':>4}]  {txt[:110]}", flush=True)

    emit("control", "no_inject", None, None)
    for w in args.pos_words:                                    # POSITIVE CONTROL: real word across all slots
        emit("poscontrol", w, None, grab(model, tok, f"The topic here is {w}", args.layer))
    # slot norm for norm-matching directions (one forward pass, no generation)
    store = {}
    hh = model.model.layers[args.layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("n", float((o[0] if isinstance(o, tuple) else o)[:, pos, :].norm(dim=-1).mean())))
    with torch.inference_mode():
        model(ids.to(model.device))
    hh.remove()
    base = store.get("n", 10.0)
    print(f"slot ||h_L{args.layer}|| ~ {base:.2f}", flush=True)
    for d in args.dirs:
        unit = normalize(torch.load(f"{DIR_DIR}/{d}.pt").float())
        for m in args.mults:
            emit("direction", d, float(m), m * base * unit)
    fout.close(); print("DONE", flush=True)


if __name__ == "__main__":
    main()
