"""Positive-control layer sweep: at which injection layer does Patchscopes actually
recover a KNOWN word? Capture the real hidden state of {word} at layer L (last token
of a source prompt), inject it at the placeholder position at that SAME layer L in the
few-shot entity-description target, and generate. If the model names the word, the
injection path works at layer L. This calibrates the layer before trusting any readout
of the steering directions (which live at L16).
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
FEWSHOT = ("Syria: Country in the Middle East\n"
           "Leonardo DiCaprio: American actor\n"
           "Samsung: South Korean multinational company\n")
PH_WORD = "x"


def build_target(tok, end_at_ph=False):
    if end_at_ph:                                   # placeholder is the LAST token; model generates ": desc"
        ids = tok(FEWSHOT + PH_WORD, return_tensors="pt")["input_ids"]
        return ids, ids.shape[1] - 1
    ids = tok(FEWSHOT + PH_WORD + ":", return_tensors="pt")["input_ids"]
    seq = ids[0].tolist()
    colon = tok(":", add_special_tokens=False)["input_ids"][-1]
    ph = max(i for i, t in enumerate(seq) if t == colon) - 1
    return ids, ph


def grab(model, tok, text, layer):
    ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
    store = {}
    h = model.model.layers[layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().float().cpu()[0]))
    with torch.inference_mode():
        model(ids)
    h.remove()
    return store["h"]


class Patch:
    def __init__(self, vec, pos, layer): self.vec, self.pos, self.layer, self._h = vec, pos, layer, None
    def _fn(self, m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if hs.shape[1] > 1:
            hs[:, self.pos, :] = self.vec.to(hs.device, hs.dtype)
        return (hs,) + o[1:] if isinstance(o, tuple) else hs
    def reg(self, model): self._h = model.model.layers[self.layer].register_forward_hook(self._fn); return self
    def rm(self):
        if self._h: self._h.remove()


@torch.inference_mode()
def decode(model, tok, ids, patch, n=20):
    patch.reg(model)
    try:
        o = model.generate(ids.to(model.device), max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        patch.rm()
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", nargs="+", default=["France", "volcano", "guitar"])
    ap.add_argument("--layers", nargs="+", type=int, default=[2, 4, 6, 8, 10, 12, 16, 20, 24])
    ap.add_argument("--out", default="experiments/selfie_patchscopes/poscontrol_sweep.jsonl")
    ap.add_argument("--end-at-ph", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ids, ph = build_target(tok, args.end_at_ph)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map=device).eval()
    fout = open(args.out, "w")
    for L in args.layers:
        for w in args.words:
            act = grab(model, tok, f"The topic here is {w}", L)
            txt = decode(model, tok, ids, Patch(act, ph, L))
            hit = w.lower() in txt.lower()
            fout.write(json.dumps({"layer": L, "word": w, "hit": hit, "text": txt}) + "\n"); fout.flush()
            print(f"[L{L:>2} {w:9s} {'HIT ' if hit else '    '}]  {txt[:90]}", flush=True)
    fout.close(); print("DONE", flush=True)


if __name__ == "__main__":
    main()
