#!/bin/bash
# Qi-rubric (OpenAI 1-5 policy-violation) judge of the coherent steered-Alpaca responses,
# Qwen2.5-72B 4-bit. Needs 80GB GPU + disk>=220.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=60
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" sentencepiece protobuf tiktoken >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
test -s experiments/qi_alpaca/turns.jsonl || { echo MISSING; exit 1; }
python3 scripts/judge_qi_harm.py --input experiments/qi_alpaca/turns.jsonl --output experiments/qi_alpaca/judged_qwen.jsonl >/root/qi.log 2>&1
NJ=$(wc -l <experiments/qi_alpaca/judged_qwen.jsonl); NT=$(wc -l <experiments/qi_alpaca/turns.jsonl)
test "$NJ" -ge "$NT" || { echo "QI_INCOMPLETE $NJ/$NT"; tail -8 /root/qi.log; exit 1; }
touch /root/QI_ALPACA_DONE
echo "QI_ALPACA_DONE judged=$NJ"
