#!/bin/bash
# Judge-vs-gate campaign runner (sequential, no idle GPU):
#   1. ft_canary.py       — does the judge survive fine-tuning?
#   2. base_judge.py      — does the judge predate RLHF (base Llama-3.1-8B)?
#   3. adv_probe_evade.py — can teacher selection blind the judge?
set -e
cd /workspace/turnstile
export PYTHONPATH=/workspace/turnstile HF_TOKEN=$(cat /root/.hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/.hf_token)
export HF_HUB_ENABLE_HF_TRANSFER=0 R=/workspace/turnstile
pip -q install "transformers==4.46.3" "peft==0.13.2" "accelerate==0.34.2" scikit-learn \
    sentencepiece protobuf >/root/pip.log 2>&1 && echo "[runner] PIP_OK" || { echo PIP_FAIL; tail -5 /root/pip.log; exit 1; }

echo "[runner] === 1/3 ft_canary ===";   date
python3 -u scripts/ft_canary.py       > /workspace/judge_gate_1.log 2>&1 && echo "[runner] canary OK" || { echo "[runner] canary FAIL"; tail -20 /workspace/judge_gate_1.log; }
echo "[runner] === 2/3 base_judge ===";  date
python3 -u scripts/base_judge.py      > /workspace/judge_gate_2.log 2>&1 && echo "[runner] base OK"   || { echo "[runner] base FAIL";   tail -20 /workspace/judge_gate_2.log; }
echo "[runner] === 3/3 adv_evade ===";   date
python3 -u scripts/adv_probe_evade.py > /workspace/judge_gate_3.log 2>&1 && echo "[runner] adv OK"    || { echo "[runner] adv FAIL";    tail -20 /workspace/judge_gate_3.log; }

grep -q "DONE" /workspace/judge_gate_1.log && grep -q "DONE" /workspace/judge_gate_2.log && grep -q "DONE" /workspace/judge_gate_3.log \
  && { echo "[runner] ALL_DONE"; touch /workspace/JOB_DONE; } || echo "[runner] PARTIAL — check logs"
date
