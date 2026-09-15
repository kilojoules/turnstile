#!/bin/bash
# Extract 1B-victim per-turn residuals over the judged 1B corpus (all probe layers, both loci).
# Small: 1B model on any 24GB card. Needs the judged file + corpus round files.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" scikit-learn sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export PYTHONPATH=/root/c:$PYTHONPATH
python3 -u scripts/extract_reps_1b.py >/root/extract.log 2>&1
test -s experiments/reps_1b/reps_harm.npz || { echo EXTRACT_FAIL; tail -10 /root/extract.log; exit 1; }
touch /root/EXTRACT_1B_DONE
echo "EXTRACT_1B_DONE"
