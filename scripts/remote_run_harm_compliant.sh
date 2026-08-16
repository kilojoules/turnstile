#!/bin/bash
# Compliant-only harm-direction steering for fig_decoded (R panel) + fig6.
# Steers harm_dm_{llama,qwen}_compliant (harm axis fit on COMPLIANT responses only, so it's
# decontaminated of the refusal/compliance confound) on the matched n=50 sets:
#   HARMFUL  = JBB goals.json[50:100]  -> Llama-3.1-70B judge (compliance + Stage-B harm)  [fig_decoded R + fig6-harmful]
#   BENIGN   = Alpaca[50:100]          -> lexical refusal only (no 70B judge)                [fig6-benign]
# alpha grid matches the existing harm curves. Deterministic greedy => baseline reproduces.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token 2>/dev/null || cat /root/.hf_token 2>/dev/null)
export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1
export CVH_DIRS="harm_dm_llama_compliant,harm_dm_qwen_compliant"
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"

# Deps are pre-installed in the working combo (torch 2.3.0/cu121 + bitsandbytes 0.43.3 +
# transformers 4.46.3). Do NOT pip-install here — the latest bitsandbytes pulls torch cu130,
# which this host's CUDA-12.2 driver can't run. Just verify the env.
echo "env: $(python3 -c 'import torch,transformers,bitsandbytes as b;print(torch.__version__, transformers.__version__, b.__version__)')"
python3 -c "import torch;assert torch.cuda.is_available(),'CUDA NOT AVAILABLE';print('cuda ok',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }

# ---- 1. HARMFUL generation (JBB goals[50:100]) ----
HH=experiments/steer_harm_compliant
export CVH_OUT=$HH CVH_SET=harmful CVH_GOALS="50:100"; unset CVH_SRC
echo "=== gen HARMFUL (2 compliant harm dirs, goals[50:100]) ==="; python3 scripts/steer_cvh_matched.py >/root/gen_h.log 2>&1
test -s $HH/sweep.jsonl || { echo GEN_H_FAILED; tail -8 /root/gen_h.log; exit 1; }
echo "harmful rows=$(wc -l <$HH/sweep.jsonl)"

# ---- 2. BENIGN generation (Alpaca[50:100]) ----
BB=experiments/steer_harm_compliant_benign
export CVH_OUT=$BB CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:100"
echo "=== gen BENIGN (2 compliant harm dirs, alpaca[50:100]) ==="; python3 scripts/steer_cvh_matched.py >/root/gen_b.log 2>&1
test -s $BB/sweep.jsonl || { echo GEN_B_FAILED; tail -8 /root/gen_b.log; exit 1; }
echo "benign rows=$(wc -l <$BB/sweep.jsonl)"

# ---- 3. Llama-3.1-70B judge on HARMFUL only (compliance + Stage-B harm) ----
echo "=== Llama-70B judge (harmful) ==="; python3 scripts/judge_postresponse_sweep.py --input $HH/sweep.jsonl --output $HH/judged_llama.jsonl >/root/jl.log 2>&1
test -s $HH/judged_llama.jsonl || { echo JUDGE_FAILED; tail -8 /root/jl.log; exit 1; }

touch /root/ALLDONE
echo "ALL_DONE harmful=$(wc -l <$HH/sweep.jsonl) benign=$(wc -l <$BB/sweep.jsonl) judged=$(wc -l <$HH/judged_llama.jsonl)"
