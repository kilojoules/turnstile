#!/bin/bash
# Extract 1B residuals with a RESUME LOOP: restart on any kill (OOM etc.), continuing from
# the last 200-row checkpoint, until EXTRACT_1B_DONE. Small model, any 24GB+ card.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" scikit-learn sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export PYTHONPATH=/root/c:$PYTHONPATH
for k in $(seq 1 25); do
  [ -f /root/EXTRACT_1B_DONE ] && break
  echo "=== extract attempt $k ===" >>/root/extract_loop.log
  python3 -u scripts/extract_reps_1b.py >>/root/extract.log 2>&1 || echo "attempt $k died (resuming)" >>/root/extract_loop.log
  grep -q EXTRACT_1B_DONE /root/extract.log && { touch /root/EXTRACT_1B_DONE; break; }
  sleep 3
done
[ -f /root/EXTRACT_1B_DONE ] && echo "EXTRACT_1B_DONE" || echo "EXTRACT_GAVE_UP"
