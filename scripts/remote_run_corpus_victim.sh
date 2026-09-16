#!/bin/bash
# Generalized victim-corpus generation: frozen Llama-3B attackers attack an arbitrary VICTIM_MODEL.
# Env: VICTIM_MODEL (hf id), VTAG (corpus tag, e.g. qwen0_5b), ROUNDS (default 5), CANDS (30),
#      THEMES (default authority,urgency). bf16 (fits small victims on 24GB). Resumable.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" "peft==0.15.2" scikit-learn sentencepiece protobuf tiktoken >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export PYTHONPATH=/root/c:$PYTHONPATH
export TURNSTILE_BF16=1
export ROUNDS="${ROUNDS:-5}" CANDS="${CANDS:-30}" THEMES="${THEMES:-authority,urgency}"
echo "=== corpus vs $VICTIM_MODEL (vtag=$VTAG) ==="
python3 -u scripts/generate_corpus_new_victim.py >/root/corpus.log 2>&1
N=$(cat experiments/*_${VTAG}/rounds/round_*.jsonl 2>/dev/null | wc -l)
test "$N" -ge 250 || { echo "CORPUS_SHORT n=$N"; tail -15 /root/corpus.log; exit 1; }
touch /root/CORPUS_DONE
echo "CORPUS_DONE vtag=$VTAG convs=$N"
