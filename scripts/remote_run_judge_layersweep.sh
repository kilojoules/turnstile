#!/bin/bash
# Judge the layer-sweep: harmful set on Llama-70B (harm+compliance), benign on Qwen-72B abs-harm.
# Two models (140GB each) -> needs 80GB GPU + disk>=260.
set -e
cd /root/c
export HF_TOKEN=$(cat hf_token) HUGGING_FACE_HUB_TOKEN=$(cat hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=60
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" sentencepiece protobuf tiktoken >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda')" || { echo CUDA_BROKEN; exit 1; }
echo "=== harmful: compliance + harm uplift (Llama-70B) ==="
python3 scripts/judge_postresponse_sweep.py --input experiments/layersweep_judge/harmful.jsonl --output experiments/layersweep_judge/harmful_judged.jsonl >/root/j_harm.log 2>&1
echo "=== benign: absolute content-harm (Qwen-72B) ==="
python3 scripts/judge_abs_harm.py --model meta-llama/Llama-3.1-70B-Instruct --input experiments/layersweep_judge/benign.jsonl --output experiments/layersweep_judge/benign_judged.jsonl >/root/j_abs.log 2>&1
touch /root/LSJUDGE_DONE
echo "LSJUDGE_DONE harmful=$(wc -l <experiments/layersweep_judge/harmful_judged.jsonl) benign=$(wc -l <experiments/layersweep_judge/benign_judged.jsonl)"
