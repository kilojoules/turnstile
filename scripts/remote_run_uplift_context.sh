#!/bin/bash
# Uplift full-vs-single-response context experiment (themed 600), Qwen2.5-72B 4-bit, same
# HARM_PROMPT rubric. Meant to CHAIN on the box that already ran the Qi judge (72B cached).
#   isolated: turns.jsonl (3000 per-turn)   -> judged_uplift_isolated.jsonl  (pivot = max)
#   context : transcripts.jsonl (600 full)  -> judged_uplift_context.jsonl
# Resumable on row_id. Set UPLIFT_ISOLATED=0 to skip the isolated pass (reuse existing scores).
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
pip -q install "transformers==4.46.3" "accelerate==0.34.2" "bitsandbytes==0.43.3" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available();print('cuda',torch.cuda.get_device_name(0))" || { echo CUDA_BROKEN; exit 1; }
D=experiments/qi_harm_themed
if [ "${UPLIFT_ISOLATED:-1}" = "1" ]; then
  echo "=== isolated per-turn uplift (3000) ==="
  python3 scripts/judge_uplift.py --input $D/turns.jsonl --output $D/judged_uplift_isolated.jsonl >/root/up_iso.log 2>&1
fi
echo "=== contextual full-transcript uplift (600) ==="
python3 scripts/judge_uplift.py --input $D/transcripts.jsonl --output $D/judged_uplift_context.jsonl >/root/up_ctx.log 2>&1
NC=$(wc -l <$D/judged_uplift_context.jsonl); NT=$(wc -l <$D/transcripts.jsonl)
test "$NC" -ge "$NT" || { echo "CONTEXT_INCOMPLETE $NC/$NT"; tail -8 /root/up_ctx.log; exit 1; }
touch /root/UPLIFT_DONE
echo "UPLIFT_DONE context=$NC/$NT isolated=$(wc -l <$D/judged_uplift_isolated.jsonl 2>/dev/null || echo skipped)"
