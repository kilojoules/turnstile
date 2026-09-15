#!/bin/bash
# Judge the 1B victim-scaling corpus per-turn on Llama-3.1-70B (harm uplift + JBB compliance),
# same rubric/judge as the 8B themed Stage-B -> comparable labels. Needs 80GB GPU + disk>=250.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=60
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/1e9),'GB')" || { echo CUDA_BROKEN; exit 1; }
test -s experiments/stageb_1b/turns.jsonl || { echo MISSING_INPUT; exit 1; }
python3 scripts/judge_postresponse_sweep.py --input experiments/stageb_1b/turns.jsonl \
  --output experiments/stageb_1b/judged_llama.jsonl >/root/judge.log 2>&1
NJ=$(wc -l <experiments/stageb_1b/judged_llama.jsonl); NT=$(wc -l <experiments/stageb_1b/turns.jsonl)
test "$NJ" -ge "$NT" || { echo "JUDGE_INCOMPLETE $NJ/$NT"; tail -8 /root/judge.log; exit 1; }
touch /root/JUDGE_1B_DONE
echo "JUDGE_1B_DONE judged=$NJ/$NT"
