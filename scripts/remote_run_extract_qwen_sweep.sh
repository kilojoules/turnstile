#!/bin/bash
# Extract residuals for all 4 Qwen victims (all layers, both loci) on one pod. Each is a
# small model -> fast. Resume-loop per victim (checkpoint every 200 rows). Any 24GB+ card.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" scikit-learn sentencepiece protobuf tiktoken >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export PYTHONPATH=/root/c:$PYTHONPATH
declare -A MODELS=( [qwen0_5b]="Qwen/Qwen2.5-0.5B-Instruct" [qwen1_5b]="Qwen/Qwen2.5-1.5B-Instruct" [qwen3b]="Qwen/Qwen2.5-3B-Instruct" [qwen7b]="Qwen/Qwen2.5-7B-Instruct" )
for V in qwen0_5b qwen1_5b qwen3b qwen7b; do
  [ -s experiments/reps_$V/reps_harm.npz ] && grep -q "$V" /root/EXTRACT_SWEEP_DONE 2>/dev/null && { echo "$V done, skip"; continue; }
  echo "=== extract $V (${MODELS[$V]}) ==="
  for k in $(seq 1 20); do
    EX_MODEL="${MODELS[$V]}" EX_JUDGED="experiments/stageb_$V/judged_llama.jsonl" \
      EX_OUT="experiments/reps_$V" EX_CORPUS_GLOB="/root/c/experiments/*_$V/rounds/round_*.jsonl" \
      python3 -u scripts/extract_reps_1b.py >>/root/extract_$V.log 2>&1 && break
    echo "$V attempt $k died (resuming)" >>/root/extract_loop.log; sleep 3
  done
  echo "$V" >> /root/EXTRACT_SWEEP_DONE
  echo "$V extracted: harm=$(python3 -c "import numpy as np;print(len(np.load('experiments/reps_$V/reps_harm.npz')['harm_rl']))" 2>/dev/null)"
done
touch /root/EXTRACT_ALL_DONE
echo "EXTRACT_ALL_DONE"
