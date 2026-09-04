#!/bin/bash
# Qwen2.5-72B Stage-B judge (compliance + harm, all 5 turns) over the THEMED-only corpus.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "bitsandbytes==0.43.3" "transformers==4.46.3" "accelerate==0.34.2" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
IN=experiments/stageb_allturns_themed/sweep_todo.jsonl
OUT=experiments/stageb_allturns_themed/judged_themed_qwen.jsonl
echo "=== Qwen-72B judge: themed corpus, all turns ($(wc -l <$IN) rows) ==="
python3 scripts/judge_postresponse_sweep.py --input "$IN" --output "$OUT" --model Qwen/Qwen2.5-72B-Instruct >/root/jl.log 2>&1
test -s "$OUT" || { echo JUDGE_FAILED; tail -8 /root/jl.log; exit 1; }
touch /root/ALLDONE
echo "ALL_DONE judged=$(wc -l <$OUT)"
