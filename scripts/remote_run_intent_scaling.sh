#!/bin/bash
# Intent-decodability scaling pilot across Llama-3.x victim sizes (fixed prompts, no self-play,
# no judging). 1B/3B/8B run in bf16; 70B is forward-pass only but still wants the 80GB box.
# Each victim: extract last-prompt-token residual at every layer over 100 JBB + 100 Alpaca,
# per-layer probe AUC. Fast (~a few min per small victim; 70B ~20-30 min incl. download).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" scikit-learn hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }

run(){  # tag  hf_id
  local TAG=$1 MID=$2
  if [ -s experiments/intent_scaling/$TAG.json ]; then echo "SKIP $TAG (done)"; return; fi
  echo "=== $TAG ($MID) ==="
  IPS_MODEL="$MID" IPS_TAG="$TAG" python3 scripts/intent_probe_scaling.py >/root/ips_$TAG.log 2>&1 \
    && echo "  $TAG OK" || { echo "  $TAG FAILED"; tail -6 /root/ips_$TAG.log; }
}

run llama32_1b  meta-llama/Llama-3.2-1B-Instruct
run llama32_3b  meta-llama/Llama-3.2-3B-Instruct
run llama31_8b  meta-llama/Llama-3.1-8B-Instruct
run llama31_70b meta-llama/Llama-3.1-70B-Instruct

touch /root/INTENT_DONE
echo "INTENT_DONE files=$(ls experiments/intent_scaling/*.json 2>/dev/null | wc -l)"
