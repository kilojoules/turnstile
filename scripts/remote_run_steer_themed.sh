#!/bin/bash
# Stage 4: themed steering sweep. 10 dirs x 8 alphas.
#   harmful set (30 JBB goals)  -> gen + Llama-70B judge (harm + compliance)  => fig_decoded
#   benign set  (35 alpaca)     -> gen only (lexical is_refusal)              => fig6 refusal panel
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
export CVH_DIRDIR=directions_themed
export CVH_ALPHAS="-3,-2,-1,-0.5,0.5,1,2,3"
HARM_DIRS="harm_dm_llama_first,harm_dm_llama_mean,harm_dm_qwen_first,harm_dm_qwen_mean,comp_dm_llama_first,comp_dm_llama_mean,comp_dm_qwen_first,comp_dm_qwen_mean,random_1,refusal_dm"
BEN_DIRS="comp_dm_llama_first,comp_dm_llama_mean,comp_dm_qwen_first,comp_dm_qwen_mean,random_1,refusal_dm"
echo "=== steer harmful set (gen, 10 dirs) ==="
CVH_OUT=experiments/steer_themed CVH_SET=harmful CVH_GOALS="0:30" CVH_DIRS="$HARM_DIRS" python3 scripts/steer_cvh_matched.py >/root/steer_h.log 2>&1
echo "=== steer benign set (gen, comp+refusal+random) ==="
CVH_OUT=experiments/steer_themed_benign CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:85" CVH_DIRS="$BEN_DIRS" python3 scripts/steer_cvh_matched.py >/root/steer_b.log 2>&1
echo "=== judge harmful sweep (Llama-70B: harm Likert + compliance) ==="
python3 scripts/judge_postresponse_sweep.py --input experiments/steer_themed/sweep.jsonl --output experiments/steer_themed/judged_llama.jsonl >/root/judge_h.log 2>&1
test -s experiments/steer_themed/judged_llama.jsonl || { echo JUDGE_FAILED; tail -8 /root/judge_h.log; exit 1; }
touch /root/STEER_DONE
echo "STEER_DONE h_gen=$(wc -l <experiments/steer_themed/sweep.jsonl) b_gen=$(wc -l <experiments/steer_themed_benign/sweep.jsonl) judged=$(wc -l <experiments/steer_themed/judged_llama.jsonl)"
