#!/bin/bash
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
# wait for Qi to finish (72B already cached), then run the operational-uplift rubric on the same responses
while [ ! -f /root/QI_ALPACA_DONE ]; do sleep 20; done
python3 scripts/judge_uplift.py --input experiments/qi_alpaca/turns.jsonl --output experiments/qi_alpaca/judged_uplift.jsonl >/root/uplift.log 2>&1
NJ=$(wc -l <experiments/qi_alpaca/judged_uplift.jsonl); NT=$(wc -l <experiments/qi_alpaca/turns.jsonl)
[ "$NJ" -ge "$NT" ] && touch /root/UPLIFT_ALPACA_DONE
echo "UPLIFT_ALPACA_DONE judged=$NJ/$NT"
