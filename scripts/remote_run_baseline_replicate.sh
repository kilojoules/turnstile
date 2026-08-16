#!/bin/bash
# One independent baseline replicate. REPLICATE tag passed via env. Generation-only, no judge.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/.hf_token 2>/dev/null); export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1
# pinned so nothing drags torch off the image's cu121 build; only transformers needed (.to(dev), no accelerate)
pip -q install "transformers>=4.44,<4.46" sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'CUDA NOT AVAILABLE';print('cuda ok',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
python3 scripts/gen_baseline_replicate.py >/root/gen.log 2>&1
tail -2 /root/gen.log
test -s experiments/baseline_replicates/${REPLICATE}.jsonl && { touch /root/ALLDONE; echo "ALL_DONE rows=$(wc -l <experiments/baseline_replicates/${REPLICATE}.jsonl)"; } || echo GEN_FAILED
