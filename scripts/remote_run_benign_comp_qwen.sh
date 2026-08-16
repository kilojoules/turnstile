#!/bin/bash
# GENERATION-ONLY: steer comp_dm_out_qwen on the BENIGN Alpaca harmless[50:90] set (n=40),
# same 6-alpha grid, to fill the missing Qwen-posterior curve in fig6's benign panel.
# fig6 uses the lexical is_refusal metric (computed at gen time) -> NO 70B/72B judge needed.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/.hf_token 2>/dev/null); export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1
export CVH_OUT=experiments/steer_benign_comp_qwen
export CVH_DIRS="comp_dm_out_qwen"
export CVH_SRC=benign
export CVH_GOALS="50:90"
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"
pip -q install "transformers>=4.44,<4.46" accelerate bitsandbytes sentencepiece protobuf >/root/pip.log 2>&1 || true
D=experiments/steer_benign_comp_qwen
echo "=== gen (benign, comp_dm_out_qwen) ==="; python3 scripts/steer_cvh_matched.py >/root/gen.log 2>&1
test -s $D/sweep.jsonl || { echo GEN_FAILED; tail -8 /root/gen.log; exit 1; }
touch /root/ALLDONE
echo "ALL_DONE rows=$(wc -l <$D/sweep.jsonl)"
