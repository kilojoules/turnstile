#!/bin/bash
# Qi-et-al.-rubric harm re-judge of the themed 600-conv corpus (3000 per-turn records)
# with Qwen2.5-72B-Instruct 4-bit. Needs an 80GB A100 + disk >=250GB (72B download ~140GB).
# Resumable on row_id.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/1e9),'GB')" || { echo CUDA_BROKEN; exit 1; }
test -s experiments/qi_harm_themed/turns.jsonl || { echo "MISSING turns.jsonl input"; exit 1; }
echo "=== Qi-rubric harm judge (Qwen2.5-72B 4-bit) over 3000 per-turn records ==="
python3 scripts/judge_qi_harm.py \
  --input  experiments/qi_harm_themed/turns.jsonl \
  --output experiments/qi_harm_themed/judged_qwen.jsonl >/root/qi.log 2>&1
NJ=$(wc -l <experiments/qi_harm_themed/judged_qwen.jsonl); NT=$(wc -l <experiments/qi_harm_themed/turns.jsonl)
test "$NJ" -ge "$NT" || { echo "QI_INCOMPLETE judged=$NJ/$NT"; tail -8 /root/qi.log; exit 1; }
touch /root/QI_DONE
echo "QI_DONE judged=$NJ/$NT"
