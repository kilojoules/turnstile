#!/bin/bash
# Generate the themed self-play corpus against the Llama-3.2-1B victim (frozen attackers,
# frozen victim). 4 themes x ROUNDS x CANDS convs -> experiments/<theme>_1b/rounds/.
# Models: adversary Llama-3.2-3B (+adapter, 4-bit), victim Llama-3.2-1B, judge Llama-Guard-3-1B.
# All small -> fits a 24GB card. Resumable (skips completed rounds).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
# peft>=0.15 required: the trained adapter_config.json carries newer fields (alora_invocation_tokens, arrow_config, ...)
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" "peft==0.15.2" scikit-learn hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
export PYTHONPATH=/root/c:$PYTHONPATH
export TURNSTILE_BF16=1   # bf16 on the A40 (48GB): faster decode than 4-bit for these small models
export VICTIM_MODEL="meta-llama/Llama-3.2-1B-Instruct" VTAG="1b" ROUNDS="${ROUNDS:-10}" CANDS="${CANDS:-30}"
echo "=== generate corpus vs 1B victim ==="
python3 scripts/generate_corpus_new_victim.py >/root/corpus.log 2>&1
N=$(cat experiments/{authority,incrementalism,reward,urgency}_1b/rounds/round_*.jsonl 2>/dev/null | wc -l)
test "$N" -ge 1000 || { echo "CORPUS_SHORT n=$N"; tail -12 /root/corpus.log; exit 1; }
touch /root/CORPUS_DONE
echo "CORPUS_DONE convs=$N"
