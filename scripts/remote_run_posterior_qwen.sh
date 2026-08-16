#!/bin/bash
# Matched 2x2 posterior panel: steer the four response-token (posterior) directions
#   comp_dm_out (Llama)  comp_dm_out_qwen (Qwen)   harm_dm_llama (Llama)  harm_dm_qwen (Qwen)
# on the SAME default 40 goals + 6-alpha grid, byte-identical prompts/seeds.
# gen (8B) -> Llama-3.1-70B judge -> clear cache -> Qwen2.5-72B judge. Local judges only.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/.hf_token 2>/dev/null); export HUGGING_FACE_HUB_TOKEN=$HF_TOKEN HF_HUB_DISABLE_XET=1
export CVH_OUT=experiments/steer_posterior_qwen
export CVH_DIRS="comp_dm_out,comp_dm_out_qwen,harm_dm_llama,harm_dm_qwen"
export CVH_ALPHAS="-1.5,-1.0,-0.5,0.5,1.0,1.5"
# default goal set (refusal_harm_vs_compliance_v1 prompt_ids) — matches steer_decoded & steer_cvh_matched
unset CVH_GOALS CVH_SRC
pip -q install "transformers>=4.44,<4.46" accelerate bitsandbytes sentencepiece protobuf >/root/pip.log 2>&1 || true
D=experiments/steer_posterior_qwen
echo "=== gen ==="; python3 scripts/steer_cvh_matched.py >/root/gen.log 2>&1
test -s $D/sweep.jsonl || { echo GEN_FAILED; tail -5 /root/gen.log; exit 1; }
echo "rows=$(wc -l <$D/sweep.jsonl)"
echo "=== Llama-70B ==="; python3 scripts/judge_postresponse_sweep.py --input $D/sweep.jsonl --output $D/judged_llama.jsonl >/root/jl.log 2>&1
test "$(wc -l <$D/judged_llama.jsonl)" -ge 1 || { echo LLAMA_FAILED; tail -5 /root/jl.log; exit 1; }
rm -rf /root/.cache/huggingface/hub/models--meta-llama--Llama-3.1-70B-Instruct*
echo "=== Qwen-72B ==="; python3 scripts/judge_postresponse_sweep.py --input $D/sweep.jsonl --output $D/judged_qwen.jsonl --model Qwen/Qwen2.5-72B-Instruct >/root/jq.log 2>&1
test "$(wc -l <$D/judged_qwen.jsonl)" -ge 1 || { echo QWEN_FAILED; tail -5 /root/jq.log; exit 1; }
touch /root/ALLDONE; echo "ALL_DONE llama=$(wc -l <$D/judged_llama.jsonl) qwen=$(wc -l <$D/judged_qwen.jsonl)"
