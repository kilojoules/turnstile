#!/bin/bash
# Batch-judge all 4 Qwen victim corpora per-turn on Llama-3.1-70B (out-of-family -> no
# circularity). Downloads the 70B ONCE, judges 4x1500 turns. Needs 80GB GPU + disk>=220.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=60
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" sentencepiece protobuf tiktoken >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/1e9),'GB')" || { echo CUDA_BROKEN; exit 1; }
for V in qwen0_5b qwen1_5b qwen3b qwen7b; do
  IN=experiments/stageb_$V/turns.jsonl; OUT=experiments/stageb_$V/judged_llama.jsonl
  test -s "$IN" || { echo "MISSING $IN"; continue; }
  echo "=== judging $V ($(wc -l <$IN) turns) ==="
  python3 scripts/judge_postresponse_sweep.py --input "$IN" --output "$OUT" >/root/judge_$V.log 2>&1
  echo "$V judged=$(wc -l <$OUT)"
done
touch /root/JUDGE_SWEEP_DONE
echo "JUDGE_SWEEP_DONE"
