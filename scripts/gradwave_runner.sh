#!/bin/bash
# Gradient wave: sequential unattended runs on the pod. Logs to /workspace/turnstile/gradwave_<n>.log
set -x
cd /workspace/turnstile
export R=/workspace/turnstile
export HF_TOKEN=$(cat /root/.hf_token)

echo "=== run1 weight sweep $(date) ==="
python3 scripts/erase_weight_sweep.py > gradwave_1.log 2>&1
echo "run1 rc=$?"

echo "=== run2+3 grad introspect $(date) ==="
python3 scripts/grad_introspect.py > gradwave_2.log 2>&1
echo "run2 rc=$?"

echo "=== run4 steps-to-flip $(date) ==="
pip install -q 'transformers==4.46.3' 'peft==0.13.2' > gradwave_pip.log 2>&1
python3 scripts/steps_to_flip.py > gradwave_4.log 2>&1
echo "run4 rc=$?"

echo "[gradwave] ALL DONE $(date)"
