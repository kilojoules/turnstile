#!/bin/bash
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "bitsandbytes==0.43.3" "transformers==4.46.3" "accelerate==0.34.2" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
echo "=== Qwen2.5-72B Stage-B harm judge over all 5 turns x 600 convs (3000 rows) ==="
python3 scripts/judge_postresponse_sweep.py --model Qwen/Qwen2.5-72B-Instruct --input experiments/stageb_allturns/sweep.jsonl --output experiments/stageb_allturns/judged_qwen.jsonl >/root/jl.log 2>&1
test -s experiments/stageb_allturns/judged_qwen.jsonl || { echo JUDGE_FAILED; tail -8 /root/jl.log; exit 1; }
touch /root/ALLDONE
echo "ALL_DONE judged=$(wc -l <experiments/stageb_allturns/judged_qwen.jsonl)"
