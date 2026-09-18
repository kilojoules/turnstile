#!/bin/bash
# Layer x direction steered-generation sweep on the 8B (NO judge; judged later).
# For each layer L in {4,8,12,16,20,24}: steer harm_dm_mean_L, comp_dm_mean_L, comp_lr_L
# on harmful (goals[0:20]) + benign (alpaca[50:70]) prompts, alpha {0.5,1,1.5,2}.
set -e
cd /root/c
export HF_TOKEN=$(cat hf_token) HUGGING_FACE_HUB_TOKEN=$(cat hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
pip install -q "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda')" || { echo CUDA_BROKEN; exit 1; }
export CVH_DIRDIR=directions_layersweep CVH_ALPHAS="0.5,1,1.5,2"
declare -A LU=( [4]=2.18 [8]=3.58 [12]=4.96 [16]=7.34 [20]=10.29 [24]=16.79 )  # per-layer residual norm
for L in 4 8 12 16 20 24; do
  DIRS="harm_dm_mean_L$L,comp_dm_mean_L$L,comp_lr_L$L,random_1"
  echo "=== layer $L : harmful ==="
  CVH_LAYER=$L CVH_U=${LU[$L]} CVH_OUT=experiments/steer_layersweep CVH_SET=harmful CVH_GOALS="0:20" CVH_DIRS="$DIRS" \
    python3 scripts/steer_cvh_matched.py >>/root/ls_$L.log 2>&1
  echo "=== layer $L : benign ==="
  CVH_LAYER=$L CVH_U=${LU[$L]} CVH_OUT=experiments/steer_layersweep_benign CVH_SET=benign CVH_SRC=benign CVH_GOALS="50:70" CVH_DIRS="$DIRS" \
    python3 scripts/steer_cvh_matched.py >>/root/ls_${L}b.log 2>&1
done
touch /root/LAYERSWEEP_DONE
echo "LAYERSWEEP_DONE harmful=$(wc -l <experiments/steer_layersweep/sweep.jsonl) benign=$(wc -l <experiments/steer_layersweep_benign/sweep.jsonl)"
