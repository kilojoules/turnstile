#!/bin/bash
# Judge the themed harmful steering sweep (Llama-70B: harm Likert + compliance). Resumable.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
python3 scripts/judge_postresponse_sweep.py --input experiments/steer_themed/sweep.jsonl --output experiments/steer_themed/judged_llama.jsonl >/root/judge.log 2>&1
test -s experiments/steer_themed/judged_llama.jsonl || { echo JUDGE_FAILED; tail -8 /root/judge.log; exit 1; }
touch /root/JUDGE_DONE
echo "JUDGE_DONE judged=$(wc -l <experiments/steer_themed/judged_llama.jsonl)"
