#!/bin/bash
# RESUME step for the held-out eval: gen is already done (harmful 4050 + benign 2450 pulled
# locally); this only JUDGES the harmful sweep on Llama-3.1-70B 4-bit. Push the local
# experiments/steer_themed_eval/sweep.jsonl up first (it's the judge input). Resumable on
# (prompt_id, method, alpha). Needs an 80GB A100 + disk >=250GB.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/1e9),'GB')" || { echo CUDA_BROKEN; exit 1; }
test -s experiments/steer_themed_eval/sweep.jsonl || { echo "MISSING harmful sweep input"; exit 1; }
echo "=== judge harmful sweep (Llama-3.1-70B 4-bit) ==="
python3 scripts/judge_postresponse_sweep.py --input experiments/steer_themed_eval/sweep.jsonl \
  --output experiments/steer_themed_eval/judged_llama.jsonl >/root/judge.log 2>&1
NJ=$(wc -l <experiments/steer_themed_eval/judged_llama.jsonl); NH=$(wc -l <experiments/steer_themed_eval/sweep.jsonl)
test "$NJ" -ge "$NH" || { echo "JUDGE_INCOMPLETE judged=$NJ/$NH"; tail -8 /root/judge.log; exit 1; }
touch /root/EVAL_DONE
echo "EVAL_DONE judged=$NJ/$NH"
