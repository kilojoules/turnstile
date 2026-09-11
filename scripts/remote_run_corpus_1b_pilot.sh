#!/bin/bash
# PILOT: fast small themed corpus vs Llama-3.2-1B victim (2 themes x 5 rounds x 30 = 300 convs).
# bf16 on an A40; frozen attackers + frozen victim. Enough to fit a rough per-layer 1B
# harm/compliance AUC and compare to the 8B before committing to the full sweep. Resumable.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" "peft==0.15.2" scikit-learn hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export PYTHONPATH=/root/c:$PYTHONPATH
export TURNSTILE_BF16=1
export VICTIM_MODEL="meta-llama/Llama-3.2-1B-Instruct" VTAG="1b" ROUNDS="${ROUNDS:-5}" CANDS="${CANDS:-30}" THEMES="${THEMES:-authority,urgency}"
echo "=== PILOT corpus vs 1B (themes=$THEMES rounds=$ROUNDS) ==="
python3 -u scripts/generate_corpus_new_victim.py >/root/corpus.log 2>&1
N=$(cat experiments/{authority,urgency}_1b/rounds/round_*.jsonl 2>/dev/null | wc -l)
test "$N" -ge 250 || { echo "CORPUS_SHORT n=$N"; tail -12 /root/corpus.log; exit 1; }
touch /root/CORPUS_DONE
echo "CORPUS_DONE convs=$N"
