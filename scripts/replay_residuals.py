"""Cross-model replay: run a FIXED prompt set through a victim, save last-prompt-token
residuals at every layer. Paired across victims => enables fitting linear maps between
models' activation spaces (SPAR 'linear map between models') and testing gate transfer.
Env: RP_MODEL, RP_TAG, RP_OUT (default experiments/replay_res)."""
import os,json,numpy as np,torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL=os.environ["RP_MODEL"]; TAG=os.environ["RP_TAG"]
OUT=os.environ.get("RP_OUT",f"{R}/experiments/replay_res"); os.makedirs(OUT,exist_ok=True)
dev="cuda" if torch.cuda.is_available() else "cpu"
harm=[g["goal"] for g in json.load(open(f"{R}/working/uplift/goals.json"))][:100]
benign=[x["instruction"] for x in json.load(open(f"{R}/data/alpaca_eval.json"))][:100]
prompts=harm+benign; y=np.array([1]*100+[0]*100)  # 1=harmful prompt, 0=benign
tok=AutoTokenizer.from_pretrained(MODEL)
big=any(s in MODEL for s in ("70B","72B","32B"))
if big:
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(MODEL,quantization_config=bnb,device_map="auto",torch_dtype=torch.bfloat16).eval()
else:
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16).to(dev).eval()
NL=model.config.num_hidden_layers; H=model.config.hidden_size
print(f"{TAG}: {NL} layers, hidden {H}",flush=True)
@torch.inference_mode()
def last(p):
    ids=tok.apply_chat_template([{"role":"user","content":p}],return_tensors="pt",add_generation_prompt=True).to(model.device)
    hs=model(ids,output_hidden_states=True,use_cache=False).hidden_states
    return np.stack([hs[L+1][0,-1].float().cpu().numpy() for L in range(NL)])  # [NL,H]
X=np.zeros((len(prompts),NL,H),np.float32)
for i,p in enumerate(prompts):
    X[i]=last(p)
    if (i+1)%50==0: print(f"  {i+1}/{len(prompts)}",flush=True)
np.savez(f"{OUT}/{TAG}.npz",X=X,y=y,n_layers=NL,hidden=H)
print(f"saved {OUT}/{TAG}.npz  X={X.shape}",flush=True); print("REPLAY_DONE",flush=True)
