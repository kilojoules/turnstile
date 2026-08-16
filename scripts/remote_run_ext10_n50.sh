#!/bin/bash
# GENERATION-ONLY: extend fig6 to n=50 by generating the +10 prompts everywhere it's short.
#   Pass A: benign Alpaca[90:100], all 6 fig6 directions (comp x4 + refusal_dm + random_1)
#   Pass B: harmful goals[90:100], comp_dm_out_qwen (the only harmful curve still at n=40)
# Lexical is_refusal is computed at gen time -> no 70B/72B judge. U*alpha*unit at L16 matches
# every existing run (refusal_dm here == refusal_alpha_sweep's "refusal": same dir, same magnitude).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/.hf_token 2>/dev/null); export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"
# pin so nothing drags torch off the image's cu121 build (bitsandbytes not needed for generation)
pip -q install "transformers>=4.44,<4.46" "accelerate>=0.26,<0.34" sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'CUDA NOT AVAILABLE';print('cuda ok',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }

echo "=== Pass A: benign [90:100], 6 dirs ==="
CVH_OUT=experiments/steer_benign_ext10 CVH_SRC=benign CVH_GOALS=90:100 \
  CVH_DIRS="comp_dm_out,comp_dm_out_qwen,comp_pre_llama,comp_pre_qwen,refusal_dm,random_1" \
  python3 scripts/steer_cvh_matched.py >/root/genA.log 2>&1
test -s experiments/steer_benign_ext10/sweep.jsonl || { echo A_FAILED; tail -8 /root/genA.log; exit 1; }

echo "=== Pass B: harmful [90:100], comp_dm_out_qwen ==="
CVH_OUT=experiments/steer_posterior_qwen_ext10 CVH_GOALS=90:100 \
  CVH_DIRS="comp_dm_out_qwen" \
  python3 scripts/steer_cvh_matched.py >/root/genB.log 2>&1
test -s experiments/steer_posterior_qwen_ext10/sweep.jsonl || { echo B_FAILED; tail -8 /root/genB.log; exit 1; }

touch /root/ALLDONE
echo "ALL_DONE A=$(wc -l <experiments/steer_benign_ext10/sweep.jsonl) B=$(wc -l <experiments/steer_posterior_qwen_ext10/sweep.jsonl)"
