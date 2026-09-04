#!/bin/bash
# Resume-loop wrapper for Stage-2 extraction on a box that silently kills the process.
# reps_harm re-runs fast each attempt; reps_comp RESUMES from its checkpoint. Loops
# until the extractor prints "ALL DONE", then sets /root/EXTRACT_DONE.
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
export PR_ROOT=/root/c
export PR_CAND=/root/c/working/uplift/stage_b_candidates_themed.jsonl
export PR_SCORES=/root/c/working/uplift/stage_b_scores_llama_themed.jsonl
export PR_QPTC=/root/c/experiments/postresponse_alllayer/qwen_per_turn_compliance_themed.jsonl
export PR_REPLAY=/root/c/experiments/postresponse_alllayer/replay_themed.pt
export PR_OUT=/root/c/experiments/postresponse_alllayer_themed
mkdir -p "$PR_OUT"
for a in $(seq 1 12); do
  test -f /root/EXTRACT_DONE && break
  echo "=== extract attempt $a $(date -u) ===" >> /root/extract.log
  python3 scripts/extract_postresponse_all_layers.py >> /root/extract.log 2>&1 || true
  if grep -q "ALL DONE" /root/extract.log; then touch /root/EXTRACT_DONE; break; fi
  echo "attempt $a ended without ALL DONE; resuming from checkpoint" >> /root/extract.log
  sleep 3
done
echo "LOOP_EXIT done=$(test -f /root/EXTRACT_DONE && echo yes || echo no)" >> /root/extract.log
