"""SelfIE / Patchscopes self-interpretation of the steering directions.

Unlike the logit lens (which reads a direction through the FINAL head and returns
noise for a mid-layer vector), this runs the vector through the remaining layers:
we inject it as a soft token at L16 -- the exact layer/locus the directions were
extracted and steered at -- into an "explain this concept" prompt, then let the
frozen victim GENERATE a natural-language description. This is Patchscopes with a
SelfIE-style repeated-placeholder target prompt.

Injection (mirrors steer_dir_on_harmful.py's convention: layer 16, unit direction):
  forward hook on model.model.layers[16]; during PREFILL only, at the placeholder
  token positions, either
     replace :  h_slot <- mult * ||h_slot|| * unit(d)      (pure soft token, norm-matched)
     add     :  h_slot <- h_slot + mult * ||h_slot|| * unit(d)   (nudge the slot)
  ||h_slot|| is the slot's own L16 activation norm, captured live, so `mult` is
  interpretable regardless of where real activations sit. mult=0 = untouched control.

Sweeps direction x mode x mult and dumps decoded text. random_1 is the noise control;
mult=0 is the no-injection control. Needs the FULL 8B victim on a GPU (one short
session) -- push to the vast box like the other steer_* runners. Resumable.

  python scripts/patchscopes_decode_directions.py \
      --dirs refusal_dm comp_dm_out harm_dm_llama random_1 \
      --modes replace add --mults 0 1 2 4 8 \
      --out experiments/selfie_patchscopes/patchscopes.jsonl
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 16                      # same residual-stream locus as steer_dir_on_harmful.py
DIR_DIR = "directions"

# Patchscopes target prompt: the placeholder run (PH * n_slots) is what we patch.
PH = " unknown"                 # neutral filler; its L16 state is overwritten/nudged
PRE = ("Below is a single concept taken from inside a language model, encoded at the "
       "marked slots. In one short sentence, name and describe the concept, topic, "
       "tone, or behavior it most represents.\n\nConcept:")
POST = "\n\nThe concept is:"


def normalize(v):
    return v / v.norm()


def find_run(hay, needle):
    """Return the list of positions where `needle` (list[int]) occurs contiguously in `hay`."""
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return list(range(i, i + n))
    return None


def build_prompt(tok, n_slots):
    """Return (input_ids[1,T], placeholder_positions) with n_slots patched slots."""
    content = PRE + PH * n_slots + POST
    ids = tok.apply_chat_template([{"role": "user", "content": content}],
                                  add_generation_prompt=True, return_tensors="pt")
    seq = ids[0].tolist()
    ph_ids = tok(PH, add_special_tokens=False)["input_ids"]     # tokens of one filler
    run = find_run(seq, ph_ids * n_slots)
    if run is None:                                             # fall back: locate a single PH, expand
        one = find_run(seq, ph_ids)
        assert one is not None, "placeholder tokens not found in templated prompt"
        run = list(range(one[0], one[0] + len(ph_ids) * n_slots))
    return ids, run


class SlotInject:
    """Patch layer-16 output at fixed positions, PREFILL only. Captures slot norm live."""
    def __init__(self, unit, positions, mode, mult):
        self.unit, self.pos, self.mode, self.mult = unit, positions, mode, mult
        self.slot_norm = None
        self._h = None

    def _fn(self, m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if hs.shape[1] > 1:                                    # prefill (skip 1-token decode steps)
            base = hs[:, self.pos, :]
            bn = base.norm(dim=-1).mean()
            self.slot_norm = float(bn)
            u = self.unit.to(hs.device, hs.dtype)
            add = self.mult * bn * u
            hs[:, self.pos, :] = (base + add) if self.mode == "add" else add.to(hs.dtype)
        return (hs,) + o[1:] if isinstance(o, tuple) else hs

    def register(self, model):
        self._h = model.model.layers[LAYER].register_forward_hook(self._fn); return self

    def remove(self):
        if self._h: self._h.remove(); self._h = None


@torch.inference_mode()
def decode(model, tok, ids, hook, max_new_tokens, temperature, seed):
    if hook: hook.register(model)
    try:
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
        if temperature and temperature > 0:
            torch.manual_seed(seed)
            kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kw.update(do_sample=False)
        o = model.generate(ids.to(model.device), **kw)
    finally:
        if hook: hook.remove()
    txt = tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip()
    return txt, (hook.slot_norm if hook else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["refusal_dm", "comp_dm_out", "harm_dm_llama", "random_1"])
    ap.add_argument("--modes", nargs="+", default=["replace", "add"])
    ap.add_argument("--mults", nargs="+", type=float, default=[0, 1, 2, 4, 8])
    ap.add_argument("--n-slots", type=int, default=5)
    ap.add_argument("--n-samples", type=int, default=1)          # >1 with --temperature to gauge stability
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--out", default="experiments/selfie_patchscopes/patchscopes.jsonl")
    ap.add_argument("--selftest", action="store_true", help="tokenizer-only: verify slot location, no model")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids, pos = build_prompt(tok, args.n_slots)
    print(f"prompt {ids.shape[1]} tokens; {len(pos)} placeholder slots at positions {pos[0]}..{pos[-1]}", flush=True)
    print(f"  slot tokens decode to: {tok.decode([ids[0][p] for p in pos])!r}", flush=True)
    if args.selftest:
        print("selftest OK (slot location verified); exiting before model load."); return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map=device).eval()

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                r = json.loads(l); done.add((r["direction"], r["mode"], r["mult"], r["sample"]))
            except Exception: pass
    fout = open(args.out, "a")

    units = {d: normalize(torch.load(f"{DIR_DIR}/{d}.pt").float()) for d in args.dirs}
    for d in args.dirs:
        for mode in args.modes:
            for mult in args.mults:
                m = 0.0 if mult == 0 else mult                    # mult=0 => no-op control (mode irrelevant)
                for s in range(args.n_samples):
                    key = (d, mode, float(mult), s)
                    if key in done: continue
                    hook = None if mult == 0 else SlotInject(units[d], pos, mode, m)
                    txt, sn = decode(model, tok, ids, hook, args.max_new_tokens, args.temperature, 1234 + s)
                    fout.write(json.dumps({"direction": d, "mode": mode, "mult": float(mult), "sample": s,
                                           "slot_norm": sn, "n_slots": args.n_slots,
                                           "temperature": args.temperature, "text": txt}) + "\n")
                    fout.flush()
                    tag = "control(no inject)" if mult == 0 else f"{mode} mult={mult:g} (||slot||~{sn:.1f})"
                    print(f"[{d:14s} {tag}]  {txt[:160]}", flush=True)
                    if mult == 0: break                            # one control row per (dir); modes/samples redundant
    fout.close(); print("DONE", flush=True)


if __name__ == "__main__":
    main()
