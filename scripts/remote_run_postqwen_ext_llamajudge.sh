#!/bin/bash
# Fill the n=50 gap for fig_decoded_steering_slides: steer the 4 POSTERIOR directions on the
# missing 10 JBB goals[90:100], then Llama-3.1-70B judge (emits BOTH judge_compliance_unsafe
# and judge_harm_likert). Output merges with steer_posterior_qwen to make all posteriors n=50.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/.hf_token 2>/dev/null); export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1
export CVH_OUT=experiments/steer_posterior_qwen_ext10j
export CVH_DIRS="comp_dm_out_qwen,harm_dm_qwen"
export CVH_GOALS="90:100"          # harmful goals.json[90:100] (unset CVH_SRC -> harmful path)
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"
unset CVH_SRC
# pin torch to the image build (driver 550 = CUDA 12.4 max) so deps can't upgrade it to cu126+
pip -q install "torch==2.4.1" "transformers>=4.44,<4.46" accelerate bitsandbytes sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'CUDA NOT AVAILABLE';print('cuda ok',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
D=experiments/steer_posterior_qwen_ext10j
echo "=== gen (4 posteriors, goals[90:100]) ==="; python3 scripts/steer_cvh_matched.py >/root/gen.log 2>&1
test -s $D/sweep.jsonl || { echo GEN_FAILED; tail -8 /root/gen.log; exit 1; }
echo "rows=$(wc -l <$D/sweep.jsonl)"
echo "=== Llama-3.1-70B judge (compliance + Stage-B harm) ==="; python3 scripts/judge_postresponse_sweep.py --input $D/sweep.jsonl --output $D/judged_llama.jsonl >/root/jl.log 2>&1
test -s $D/judged_llama.jsonl || { echo JUDGE_FAILED; tail -8 /root/jl.log; exit 1; }
touch /root/ALLDONE
echo "ALL_DONE gen=$(wc -l <$D/sweep.jsonl) judged=$(wc -l <$D/judged_llama.jsonl)"
