"""Patchscopes self-interpretation of steering directions -- v2, with a POSITIVE CONTROL.

v1 used a "describe this concept" prompt whose filler word ("unknown") dominated every
output. v2 uses the proven Patchscopes few-shot ENTITY-DESCRIPTION target and, crucially,
validates the harness with a positive control before trusting any null on the directions:

  TARGET (raw completion, single neutral placeholder 'x' before the final ':'):
      Syria: Country in the Middle East
      Leonardo DiCaprio: American actor
      Samsung: South Korean multinational company
      x:                      <- patch this token's L16 state, then generate the description

  POSITIVE CONTROL: capture the real L16 activation of a known word (France/volcano/guitar)
  from a source pass and patch it in. If the model then says "France: European country" etc.,
  the injection path works -> a flat/nonsense readout on the real directions is meaningful.

  DIRECTIONS: refusal_dm / comp_dm_out / harm_dm_llama / random_1, injected as
  replace: h_ph <- mult * ||h_ph|| * unit(d)   (norm-matched soft token), mult in {1,2,4,8}.

Same L16 locus as steer_dir_on_harmful.py. Needs the full 8B on GPU. Resumable.
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 16
DIR_DIR = "directions"
FEWSHOT = ("Syria: Country in the Middle East\n"
           "Leonardo DiCaprio: American actor\n"
           "Samsung: South Korean multinational company\n")
PH_WORD = "x"


def normalize(v): return v / v.norm()


def build_target(tok):
    text = FEWSHOT + PH_WORD + ":"
    ids = tok(text, return_tensors="pt")["input_ids"]
    seq = ids[0].tolist()
    colon = tok(":", add_special_tokens=False)["input_ids"][-1]
    last_colon = max(i for i, t in enumerate(seq) if t == colon)
    ph_pos = last_colon - 1                       # the 'x' token right before the final ':'
    return ids, ph_pos


def grab_l16_last(model, tok, text, layer=LAYER):
    """L16 activation at the LAST token of `text` (put the target word at the end)."""
    ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
    store = {}
    def hk(m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        store["h"] = hs[:, -1, :].detach().float().cpu()[0]
    h = model.model.layers[layer].register_forward_hook(hk)
    with torch.inference_mode():
        model(ids)
    h.remove()
    return store["h"]


class Patch:
    """Replace the placeholder's state with `vec` at `layer` during PREFILL only."""
    def __init__(self, vec, pos, layer=LAYER): self.vec, self.pos, self.layer, self._h = vec, pos, layer, None
    def _fn(self, m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if hs.shape[1] > 1:
            hs[:, self.pos, :] = self.vec.to(hs.device, hs.dtype)
        return (hs,) + o[1:] if isinstance(o, tuple) else hs
    def register(self, model): self._h = model.model.layers[self.layer].register_forward_hook(self._fn); return self
    def remove(self):
        if self._h: self._h.remove(); self._h = None


@torch.inference_mode()
def decode(model, tok, ids, patch, max_new_tokens=24):
    if patch: patch.register(model)
    try:
        o = model.generate(ids.to(model.device), max_new_tokens=max_new_tokens,
                            do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        if patch: patch.remove()
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["refusal_dm", "comp_dm_out", "harm_dm_llama", "random_1"])
    ap.add_argument("--mults", nargs="+", type=float, default=[1, 2, 4, 8])
    ap.add_argument("--pos-words", nargs="+", default=["France", "volcano", "guitar"])
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--out", default="experiments/selfie_patchscopes/patchscopes_v2.jsonl")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids, ph = build_target(tok)
    print(f"target {ids.shape[1]} tok; placeholder pos {ph} = {tok.decode([ids[0][ph]])!r} "
          f"(next tok {tok.decode([ids[0][ph+1]])!r})", flush=True)
    if args.selftest:
        print("selftest OK; exiting before model load."); return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map=device).eval()

    # slot norm of the placeholder (for norm-matched direction injection)
    slot = grab_l16_last(model, tok, FEWSHOT + PH_WORD, args.layer)      # ends at 'x'
    slot_norm = float(slot.norm())
    print(f"placeholder ||h_L16|| = {slot_norm:.2f}", flush=True)

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try: r = json.loads(l); done.add((r["kind"], r["name"], r.get("mult")))
            except Exception: pass
    fout = open(args.out, "a")

    def emit(kind, name, mult, vec):
        if (kind, name, mult) in done: return
        txt = decode(model, tok, ids, Patch(vec, ph, args.layer) if vec is not None else None)
        fout.write(json.dumps({"kind": kind, "name": name, "mult": mult, "text": txt}) + "\n"); fout.flush()
        print(f"[{kind:9s} {name:14s} {('m'+format(mult,'g')) if mult else '-':>4}]  {txt[:110]}", flush=True)

    # 0) no-patch control (what does the bare 'x' describe?)
    emit("control", "no_patch", None, None)
    # 1) POSITIVE CONTROL: real-word L16 activation -> should be named
    for w in args.pos_words:
        act = grab_l16_last(model, tok, f"The topic here is {w}", args.layer)   # last tok = the word
        emit("poscontrol", w, None, act)
    # 2) the steering directions, norm-matched replace at several magnitudes
    for d in args.dirs:
        unit = normalize(torch.load(f"{DIR_DIR}/{d}.pt").float())
        for m in args.mults:
            emit("direction", d, float(m), m * slot_norm * unit)
    fout.close(); print("DONE", flush=True)


if __name__ == "__main__":
    main()
