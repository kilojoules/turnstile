#!/bin/bash
# Drive one victim-judge round on the vast.ai instance, then analyze locally.
# Usage: rubric_round.sh <tag> <rubric_basename> [primary_arm]
#   e.g. bash scripts/rubric_round.sh round_1 rubric_v1.md
# Reads ssh target from experiments/rubric_distill/instance.txt
set -e
TAG=$1; RUBRIC=$2; PRIMARY=${3:-}
R=/Users/julianquick/portfolio_copy/turnstile
read -r INSTANCE_ID SSH_HOST SSH_PORT < "$R/experiments/rubric_distill/instance.txt"
SSHOPTS="-p $SSH_PORT -o StrictHostKeyChecking=no"
GEN_OK=$(ssh $SSHOPTS root@$SSH_HOST "ls /workspace/turnstile/experiments/rubric_distill/generations/ 2>/dev/null | wc -l")

# 1. sync rubric + judge script
rsync -q -e "ssh $SSHOPTS" "$R/experiments/rubric_distill/rubrics/$RUBRIC" \
    root@$SSH_HOST:/workspace/turnstile/rubric_current.md
rsync -q -e "ssh $SSHOPTS" "$R/scripts/victim_judge.py" \
    root@$SSH_HOST:/workspace/turnstile/scripts/

# 2. run judge on pod (orig + all erase arms)
ssh $SSHOPTS root@$SSH_HOST "cd /workspace/turnstile && export HF_TOKEN=\$(cat /root/.hf_token) && \
    RUBRIC=/workspace/turnstile/rubric_current.md TAG=$TAG python scripts/victim_judge.py"

# 3. pull results
mkdir -p "$R/experiments/rubric_distill/judged/$TAG"
rsync -q -e "ssh $SSHOPTS" root@$SSH_HOST:/workspace/turnstile/experiments/rubric_distill/judged/$TAG/ \
    "$R/experiments/rubric_distill/judged/$TAG/"

# 4. analyze locally
cd "$R" && PRIMARY=$PRIMARY python3 scripts/analyze_rubric_round.py "$TAG"
