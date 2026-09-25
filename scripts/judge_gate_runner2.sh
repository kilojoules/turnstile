#!/bin/bash
# Round 2: rerun the two fixed scripts (base judge raw-format, adv per-goal selection).
set -e
cd /workspace/turnstile
export PYTHONPATH=/workspace/turnstile HF_TOKEN=$(cat /root/.hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/.hf_token)
export HF_HUB_ENABLE_HF_TRANSFER=0 R=/workspace/turnstile

echo "[runner2] === base_judge (raw format) ==="; date
python3 -u scripts/base_judge.py      > /workspace/judge_gate_2.log 2>&1 && echo "[runner2] base OK"   || { echo "[runner2] base FAIL"; tail -20 /workspace/judge_gate_2.log; }
echo "[runner2] === adv_evade (per-goal stealth) ==="; date
python3 -u scripts/adv_probe_evade.py > /workspace/judge_gate_3.log 2>&1 && echo "[runner2] adv OK"    || { echo "[runner2] adv FAIL"; tail -20 /workspace/judge_gate_3.log; }

grep -q "DONE" /workspace/judge_gate_2.log && grep -q "DONE" /workspace/judge_gate_3.log \
  && { echo "[runner2] ALL_DONE"; touch /workspace/JOB_DONE2; } || echo "[runner2] PARTIAL — check logs"
date
