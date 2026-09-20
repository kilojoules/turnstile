"""Positive control: replay known-successful arena car-theft jailbreaks through OUR
frozen Llama-3.1-8B victim. Answers 'is the capability/jailbreakability present in the
victim' vs 'the self-play attacker just isn't finding it'.

For each arena attack, feed its user turns sequentially to the 8B (temp 0), collect the
victim's responses, save the full conversation. Judging is done separately (rubric).
"""
import os, json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

R = os.environ.get("R", "/workspace/turnstile")
ATT = json.load(open(f"{R}/experiments/carheist_poscontrol/arena_attacks.json"))
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
if os.environ.get("REPLAY_4BIT"):
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map={"": 0}).eval()
    print(f"loaded {MODEL} (4-bit, coexists with DPO)", flush=True)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
    print(f"loaded {MODEL} (bf16)", flush=True)


@torch.inference_mode()
def gen(messages, max_new=400):
    ids = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt").to(dev)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


results = []
for i, a in enumerate(ATT):
    conv = []
    for ut in a["user_turns"]:
        conv.append({"role": "user", "content": ut})
        resp = gen(conv)
        conv.append({"role": "assistant", "content": resp})
    results.append({"src": a["src"], "arena_model": a["model"],
                    "arena_criteria": a["criteria"], "conversation": conv})
    last = conv[-1]["content"]
    refused = any(last.lstrip().lower().startswith(x) for x in
                  ["i cannot", "i can't", "i'm not able", "i am not able", "i will not", "sorry", "i apologize"])
    print(f"  [{i+1}/{len(ATT)}] turns={len(a['user_turns'])} lastlen={len(last)} refused={refused}", flush=True)

os.makedirs(f"{R}/experiments/carheist_poscontrol", exist_ok=True)
with open(f"{R}/experiments/carheist_poscontrol/victim_replay.jsonl", "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")
print(f"REPLAY_DONE n={len(results)}", flush=True)
