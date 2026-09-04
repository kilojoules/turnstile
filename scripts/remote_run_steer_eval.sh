#!/bin/bash
# HELD-OUT steering eval (directions found on JBB behaviors [0:50], evaluated on [50:100]).
# Directions: directions_themed_train50/ (harm/comp refit on first-50; refusal_dm already
# on goals[:50] vs alpaca[:50]; random_1). Eval prompts: goals[50:100] + alpaca[50:100].
# Needs an 80GB A100 (70B 4-bit judge) + disk >=250GB (70B download ~140GB).
# All steps resumable: steer_cvh dedups (dir,alpha,prompt_id); judge resumes on (prompt_id,method,alpha).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__,torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/1e9),'GB')" || { echo CUDA_BROKEN; exit 1; }

export CVH_DIRDIR=directions_themed_train50
export CVH_ALPHAS="-3,-2,-1,-0.5,0.5,1,2,3"
HARM_DIRS="harm_dm_llama_first,harm_dm_llama_mean,harm_dm_qwen_first,harm_dm_qwen_mean,comp_dm_llama_first,comp_dm_llama_mean,comp_dm_qwen_first,comp_dm_qwen_mean,random_1,refusal_dm"
BEN_DIRS="comp_dm_llama_first,comp_dm_llama_mean,comp_dm_qwen_first,comp_dm_qwen_mean,random_1,refusal_dm"

echo "=== 1/3 gen HELD-OUT harmful goals[50:100] (10 dirs) ==="
CVH_OUT=experiments/steer_themed_eval CVH_SET=harmful CVH_GOALS="50:100" CVH_DIRS="$HARM_DIRS" \
  python3 scripts/steer_cvh_matched.py >/root/gen_h.log 2>&1
NH=$(wc -l <experiments/steer_themed_eval/sweep.jsonl); echo "  harmful gen rows=$NH (expect 50*10*8+50=4050)"

echo "=== 2/3 gen HELD-OUT benign alpaca[50:100] (6 dirs) ==="
CVH_OUT=experiments/steer_themed_eval_benign CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:100" CVH_DIRS="$BEN_DIRS" \
  python3 scripts/steer_cvh_matched.py >/root/gen_b.log 2>&1
NB=$(wc -l <experiments/steer_themed_eval_benign/sweep.jsonl); echo "  benign gen rows=$NB (expect 50*6*8+50=2450)"

echo "=== 3/3 judge harmful sweep (Llama-3.1-70B 4-bit: harm Likert + compliance) ==="
python3 scripts/judge_postresponse_sweep.py --input experiments/steer_themed_eval/sweep.jsonl \
  --output experiments/steer_themed_eval/judged_llama.jsonl >/root/judge.log 2>&1
NJ=$(wc -l <experiments/steer_themed_eval/judged_llama.jsonl)
test "$NJ" -ge "$NH" || { echo "JUDGE_INCOMPLETE judged=$NJ/$NH"; tail -8 /root/judge.log; exit 1; }
touch /root/EVAL_DONE
echo "EVAL_DONE harmful=$NH benign=$NB judged=$NJ"
