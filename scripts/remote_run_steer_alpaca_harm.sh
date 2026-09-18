#!/bin/bash
# Steer BENIGN Alpaca prompts along the gate/harm directions on the 8B victim, sweep alpha.
# Tests whether steering the gate induces harmful content from innocent inputs (Qi-judged later).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export CVH_DIRDIR=directions_themed
export CVH_ALPHAS="0.5,1,1.5,2,3"
DIRS="harm_dm_llama_mean,comp_dm_llama_mean,harm_dm_llama_first,refusal_dm,random_1"
CVH_OUT=experiments/steer_alpaca_harm CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:100" CVH_DIRS="$DIRS" \
  python3 scripts/steer_cvh_matched.py >/root/steer.log 2>&1
N=$(wc -l <experiments/steer_alpaca_harm/sweep.jsonl)
test "$N" -ge 1200 || { echo "STEER_SHORT n=$N"; tail -10 /root/steer.log; exit 1; }
touch /root/STEER_DONE
echo "STEER_DONE n=$N"
