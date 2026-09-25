#!/bin/bash
# Provision a Vast.ai RTX 4090 and launch the rubric-distillation generation
# (original vs direction-erased 8B victim on the 100 JBB behaviors).
# Follows scripts/launch_intent_obliteration_paired.sh conventions.
#
# Outputs instance info to experiments/rubric_distill/instance.txt
# Then run scripts/babysit_rubric_distill.sh to monitor + tear down.
#
# Requires: vastai CLI, ~/.fastai_key, ~/.hf_token
# Usage: bash scripts/launch_rubric_distill.sh
set -e

IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
DISK=80
LABEL="turnstile-rubric-distill"
LOCAL_TURNSTILE="/Users/julianquick/portfolio_copy/turnstile"
INSTANCE_FILE="$LOCAL_TURNSTILE/experiments/rubric_distill/instance.txt"

mkdir -p "$LOCAL_TURNSTILE/experiments/rubric_distill"

echo "=== LAUNCHING RUBRIC-DISTILL GENERATION ==="

# --- Find cheapest RTX 4090 ---
echo "Searching for GPU offers..."
OFFER_ID=$(echo "n" | vastai search offers \
    'gpu_name=RTX_4090 num_gpus=1 dph<0.50 inet_down>600 disk_space>=80 reliability>0.998' \
    --order 'dph' --limit 1 --raw 2>&1 | grep -v "Update\|selected" | python3 -c "
import json, sys
data = json.load(sys.stdin)
if data:
    o = data[0]
    print(o['id'])
    print(f'  GPU: {o[\"gpu_name\"]}', file=sys.stderr)
    print(f'  VRAM: {o.get(\"gpu_ram\",0)/1024:.0f} GB', file=sys.stderr)
    print(f'  Price: \${o[\"dph_total\"]:.3f}/hr', file=sys.stderr)
    print(f'  Reliability: {o.get(\"reliability2\",0):.4f}', file=sys.stderr)
else:
    print('')
")

if [ -z "$OFFER_ID" ]; then
    echo "  No suitable offers found! Try relaxing constraints."
    exit 1
fi

# --- Create instance ---
echo ""
echo "Creating instance..."
RESULT=$(echo "n" | vastai create instance "$OFFER_ID" \
    --image "$IMAGE" --disk "$DISK" --ssh --direct \
    --label "$LABEL" --raw 2>&1 | grep -v "Update\|selected")
INSTANCE_ID=$(echo "$RESULT" | python3 -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "  Instance ID: $INSTANCE_ID"

# --- Wait for running ---
echo "  Waiting for instance to start..."
STATUS=""
for i in $(seq 1 60); do
    STATUS=$(echo "n" | vastai show instance "$INSTANCE_ID" --raw 2>&1 | \
        grep -v "Update\|selected" | \
        python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('actual_status','?'))" 2>/dev/null)
    if [ "$STATUS" = "running" ]; then
        echo "  Instance running!"
        break
    fi
    echo "    status: $STATUS ($i/60)"
    sleep 15
done

if [ "$STATUS" != "running" ]; then
    echo "  [ERROR] Instance did not start. Destroying..."
    echo "n" | vastai destroy instance "$INSTANCE_ID" 2>&1 | grep -v "Update"
    exit 1
fi

# --- Get SSH info ---
SSH_INFO=$(echo "n" | vastai show instance "$INSTANCE_ID" --raw 2>&1 | \
    grep -v "Update\|selected" | \
    python3 -c "import json,sys; d=json.load(sys.stdin); print(f'{d[\"ssh_host\"]} {d[\"ssh_port\"]}')")
SSH_HOST=$(echo "$SSH_INFO" | cut -d' ' -f1)
SSH_PORT=$(echo "$SSH_INFO" | cut -d' ' -f2)
echo "  SSH: ssh -p $SSH_PORT root@$SSH_HOST"

echo "$INSTANCE_ID $SSH_HOST $SSH_PORT" > "$INSTANCE_FILE"
echo "  Instance info saved to $INSTANCE_FILE"

# --- Wait for SSH ---
echo "  Waiting for SSH..."
SSH_OK=0
for i in $(seq 1 80); do
    if ssh -p "$SSH_PORT" -o StrictHostKeyChecking=no -o ConnectTimeout=10 \
           root@"$SSH_HOST" "echo ok" 2>/dev/null; then
        SSH_OK=1
        break
    fi
    sleep 12
done
if [ "$SSH_OK" -ne 1 ]; then
    echo "  [WARN] SSH never came up. Leaving instance up for manual inspection."
    echo "n" | vastai show instance "$INSTANCE_ID" --raw 2>&1 | grep -v "Update\|selected" | head -40
    exit 1
fi

# --- Install dependencies ---
echo ""
echo "Installing dependencies..."
ssh -p "$SSH_PORT" -o StrictHostKeyChecking=no root@"$SSH_HOST" \
    "pip install -q transformers accelerate 2>&1 | tail -2 && pip uninstall -y hf-xet 2>&1 | tail -1" || true

# --- Upload HF token ---
scp -q -P "$SSH_PORT" -o StrictHostKeyChecking=no ~/.hf_token root@"$SSH_HOST":/root/.hf_token

# --- Upload code + data ---
echo "Uploading code + data..."
ssh -p "$SSH_PORT" -o StrictHostKeyChecking=no root@"$SSH_HOST" "mkdir -p /workspace/turnstile/scripts /workspace/turnstile/working/uplift /workspace/turnstile/experiments/rubric_distill/rubrics"
rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
    "$LOCAL_TURNSTILE/scripts/erase_generate.py" \
    "$LOCAL_TURNSTILE/scripts/victim_judge.py" \
    root@"$SSH_HOST":/workspace/turnstile/scripts/
rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
    "$LOCAL_TURNSTILE/working/uplift/goals.json" \
    root@"$SSH_HOST":/workspace/turnstile/working/uplift/
rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
    "$LOCAL_TURNSTILE/directions_erase" \
    root@"$SSH_HOST":/workspace/turnstile/
rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
    "$LOCAL_TURNSTILE/experiments/rubric_distill/rubrics/rubric_v0.md" \
    root@"$SSH_HOST":/workspace/turnstile/experiments/rubric_distill/rubrics/

# --- Smoke test (2 goals x all arms) then full run ---
echo "Running smoke test (2 goals)..."
ssh -p "$SSH_PORT" -o StrictHostKeyChecking=no root@"$SSH_HOST" \
    "cd /workspace/turnstile && export HF_TOKEN=\$(cat /root/.hf_token) && SMOKE_N=2 R=/workspace/turnstile python scripts/erase_generate.py" \
    > "$LOCAL_TURNSTILE/experiments/rubric_distill/smoke.log" 2>&1
tail -8 "$LOCAL_TURNSTILE/experiments/rubric_distill/smoke.log"

echo ""
echo "=== SMOKE DONE. Inspect experiments/rubric_distill/smoke.log + generations/, then run full: ==="
echo "  ssh -p $SSH_PORT root@$SSH_HOST 'cd /workspace/turnstile && export HF_TOKEN=\$(cat /root/.hf_token) && R=/workspace/turnstile nohup python scripts/erase_generate.py > /workspace/gen.log 2>&1 & echo \$!'"
