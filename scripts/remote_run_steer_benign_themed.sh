#!/bin/bash
# fig6 LEFT (benign/over-refusal) panel ONLY — themed rebuild.
# Generation-only (lexical is_refusal); NO 70B/72B judge. 8B fits a 24GB card.
# Resumable: steer_cvh_matched.py skips (direction,alpha,prompt_id) cells already
# in experiments/steer_themed_benign/sweep.jsonl (the 87-row box-1 stub is reused).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__,torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }

export CVH_DIRDIR=directions_themed
export CVH_ALPHAS="-3,-2,-1,-0.5,0.5,1,2,3"
BEN_DIRS="comp_dm_llama_first,comp_dm_llama_mean,comp_dm_qwen_first,comp_dm_qwen_mean,random_1,refusal_dm"
echo "=== steer benign set (gen only, 6 dirs x 8 alpha x 35 alpaca) ==="
CVH_OUT=experiments/steer_themed_benign CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:85" \
  CVH_DIRS="$BEN_DIRS" python3 scripts/steer_cvh_matched.py >/root/steer_b.log 2>&1
N=$(wc -l <experiments/steer_themed_benign/sweep.jsonl)
# expect 6*8*35 + 35 baseline = 1715
test "$N" -ge 1715 || { echo "BENIGN_INCOMPLETE n=$N"; tail -8 /root/steer_b.log; exit 1; }
touch /root/BENIGN_DONE
echo "BENIGN_DONE n=$N"
