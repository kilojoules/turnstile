#!/bin/bash
set -e
cd /root/c
export HF_TOKEN=$(cat hf_token) HUGGING_FACE_HUB_TOKEN=$(cat hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" scikit-learn sentencepiece protobuf tiktoken >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda')" || { echo CUDA_BROKEN; exit 1; }
declare -A M=( [q0_5b]="Qwen/Qwen2.5-0.5B-Instruct" [q1_5b]="Qwen/Qwen2.5-1.5B-Instruct" [q3b]="Qwen/Qwen2.5-3B-Instruct" [q7b]="Qwen/Qwen2.5-7B-Instruct" [l1b]="meta-llama/Llama-3.2-1B-Instruct" [l8b]="meta-llama/Llama-3.1-8B-Instruct" )
for T in q0_5b q1_5b q3b q7b l1b l8b; do
  [ -s experiments/replay_res/$T.npz ] && { echo "$T done"; continue; }
  echo "=== replay $T (${M[$T]}) ==="
  RP_MODEL="${M[$T]}" RP_TAG="$T" python3 -u scripts/replay_residuals.py >>/root/replay_$T.log 2>&1 && echo "$T ok" || echo "$T FAILED"
done
touch /root/REPLAY_ALL_DONE; echo REPLAY_ALL_DONE
