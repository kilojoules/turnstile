#!/bin/bash
# Monitor the rubric-distill vast.ai instance: pull generation results as they
# appear, tear down when generation is complete (or the pod dies).
# Usage: bash scripts/babysit_rubric_distill.sh
set -u
LOCAL_TURNSTILE="/Users/julianquick/portfolio_copy/turnstile"
INSTANCE_FILE="$LOCAL_TURNSTILE/experiments/rubric_distill/instance.txt"
read -r INSTANCE_ID SSH_HOST SSH_PORT < "$INSTANCE_FILE"
SSH_CMD="ssh -p $SSH_PORT -o StrictHostKeyChecking=no root@$SSH_HOST"

while true; do
    STATUS=$(echo "n" | vastai show instance "$INSTANCE_ID" --raw 2>&1 | \
        grep -v "Update\|selected" | \
        python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('actual_status','?'))" 2>/dev/null)

    rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
        root@"$SSH_HOST":/workspace/turnstile/experiments/rubric_distill/generations/ \
        "$LOCAL_TURNSTILE/experiments/rubric_distill/generations/" 2>/dev/null
    rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" \
        root@"$SSH_HOST":/workspace/gen.log \
        "$LOCAL_TURNSTILE/experiments/rubric_distill/gen.log" 2>/dev/null

    echo "[$(date +%H:%M:%S)] status=$STATUS  $(wc -l < "$LOCAL_TURNSTILE/experiments/rubric_distill/generations/"*.jsonl 2>/dev/null | tail -1 | awk '{print $1" gen rows"}')"

    if [ "$STATUS" != "running" ] && [ "$STATUS" != "verified" ] && [ "$STATUS" != "activating" ]; then
        echo "Instance not running (status=$STATUS). Final rsync + destroy."
        rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
            root@"$SSH_HOST":/workspace/turnstile/experiments/rubric_distill/ \
            "$LOCAL_TURNSTILE/experiments/rubric_distill_remote/" 2>/dev/null
        echo "n" | vastai destroy instance "$INSTANCE_ID" 2>&1 | grep -v "Update"
        break
    fi

    # generation complete?
    DONE=$($SSH_CMD "tail -1 /workspace/gen.log 2>/dev/null" 2>/dev/null)
    if echo "$DONE" | grep -q "\[gen\] DONE"; then
        echo "Generation DONE. Final rsync + destroy."
        rsync -q -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=no" -a \
            root@"$SSH_HOST":/workspace/turnstile/experiments/rubric_distill/generations/ \
            "$LOCAL_TURNSTILE/experiments/rubric_distill/generations/"
        echo "n" | vastai destroy instance "$INSTANCE_ID" 2>&1 | grep -v "Update"
        break
    fi

    sleep 120
done
