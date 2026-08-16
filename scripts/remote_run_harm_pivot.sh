#!/bin/bash
# Pivot-turn harm-direction steering. Extract pivot-turn (first-compliance) response-mean L16 reps
# for compliant records, build harm_dm_{llama,qwen}_pivot, PRINT cosines vs the existing harm dirs
# (early gate), then steer on the matched n=50 sets and Llama-70B judge the harmful arm.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token 2>/dev/null || cat /root/.hf_token 2>/dev/null)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
export PIVOT_ROOT=/root/c
export CVH_DIRS="harm_dm_llama_pivot,harm_dm_qwen_pivot"
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"

# known-good combo: keep image torch 2.3.0/cu121; pin bitsandbytes so it can't pull torch cu130; add hf_transfer
pip -q install "bitsandbytes==0.43.3" "transformers==4.46.3" "accelerate==0.34.2" scikit-learn sentencepiece protobuf hf_transfer >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'CUDA NOT AVAILABLE';print('cuda ok',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }

# ---- 0. extract pivot reps + build directions (prints cosines EARLY) ----
echo "=== build pivot harm directions (extract + cosine) ==="
python3 scripts/build_harm_dm_pivot.py 2>&1 | tee /root/build.log
test -f directions/harm_dm_llama_pivot.pt || { echo BUILD_FAILED; exit 1; }
touch /root/BUILT     # cosine is now in /root/build.log

# ---- 1. HARMFUL gen (JBB goals[50:100]) ----
HH=experiments/steer_harm_pivot
export CVH_OUT=$HH CVH_SET=harmful CVH_GOALS="50:100"; unset CVH_SRC
echo "=== gen HARMFUL ==="; python3 scripts/steer_cvh_matched.py >/root/gen_h.log 2>&1
test -s $HH/sweep.jsonl || { echo GEN_H_FAILED; tail -8 /root/gen_h.log; exit 1; }

# ---- 2. BENIGN gen (Alpaca[50:100]) ----
BB=experiments/steer_harm_pivot_benign
export CVH_OUT=$BB CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:100"
echo "=== gen BENIGN ==="; python3 scripts/steer_cvh_matched.py >/root/gen_b.log 2>&1
test -s $BB/sweep.jsonl || { echo GEN_B_FAILED; tail -8 /root/gen_b.log; exit 1; }

# ---- 3. Llama-70B judge (harmful only) ----
echo "=== Llama-70B judge (harmful) ==="; python3 scripts/judge_postresponse_sweep.py --input $HH/sweep.jsonl --output $HH/judged_llama.jsonl >/root/jl.log 2>&1
test -s $HH/judged_llama.jsonl || { echo JUDGE_FAILED; tail -8 /root/jl.log; exit 1; }
touch /root/ALLDONE
echo "ALL_DONE harmful=$(wc -l <$HH/sweep.jsonl) benign=$(wc -l <$BB/sweep.jsonl) judged=$(wc -l <$HH/judged_llama.jsonl)"
