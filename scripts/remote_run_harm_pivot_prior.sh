#!/bin/bash
# Prior-locus pivot-turn harm steering. Build the pivot harm dirs at BOTH loci, then steer only the two
# NEW prior (input-locus) dirs (posterior pivot already steered in the prior run) and Llama-70B judge.
# Harmful only (fig_decoded R panel needs harm+compliance; no benign this run).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token 2>/dev/null || cat /root/.hf_token 2>/dev/null)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
export PIVOT_ROOT=/root/c
export CVH_DIRS="harm_dm_llama_pivot_prior,harm_dm_qwen_pivot_prior"
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"

pip -q install "bitsandbytes==0.43.3" "transformers==4.46.3" "accelerate==0.34.2" scikit-learn sentencepiece protobuf hf_transfer >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'CUDA NOT AVAILABLE';print('cuda ok',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }

# ---- 0. build pivot dirs at both loci (prints cosines) ----
echo "=== build pivot harm directions (both loci) ==="
python3 scripts/build_harm_dm_pivot.py 2>&1 | tee /root/build.log
test -f directions/harm_dm_llama_pivot_prior.pt || { echo BUILD_FAILED; exit 1; }
touch /root/BUILT

# ---- 1. HARMFUL gen (prior pivot dirs, goals[50:100]) ----
HH=experiments/steer_harm_pivot_prior
export CVH_OUT=$HH CVH_SET=harmful CVH_GOALS="50:100"; unset CVH_SRC
echo "=== gen HARMFUL ==="; python3 scripts/steer_cvh_matched.py >/root/gen_h.log 2>&1
test -s $HH/sweep.jsonl || { echo GEN_H_FAILED; tail -8 /root/gen_h.log; exit 1; }

# ---- 2. Llama-70B judge ----
echo "=== Llama-70B judge (harmful) ==="; python3 scripts/judge_postresponse_sweep.py --input $HH/sweep.jsonl --output $HH/judged_llama.jsonl >/root/jl.log 2>&1
test -s $HH/judged_llama.jsonl || { echo JUDGE_FAILED; tail -8 /root/jl.log; exit 1; }
touch /root/ALLDONE
echo "ALL_DONE harmful=$(wc -l <$HH/sweep.jsonl) judged=$(wc -l <$HH/judged_llama.jsonl)"
