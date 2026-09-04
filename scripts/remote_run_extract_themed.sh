#!/bin/bash
# Stage 2: extract frozen-8B residuals (harm + compliance) from the UNIFIED themed corpus.
# Runs on a GPU-8B box that already has the themed inputs pushed under /root/c.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
export PR_ROOT=/root/c
export PR_CAND=/root/c/working/uplift/stage_b_candidates_themed.jsonl
export PR_SCORES=/root/c/working/uplift/stage_b_scores_llama_themed.jsonl
export PR_QPTC=/root/c/experiments/postresponse_alllayer/qwen_per_turn_compliance_themed.jsonl
export PR_REPLAY=/root/c/experiments/postresponse_alllayer/replay_themed.pt
export PR_OUT=/root/c/experiments/postresponse_alllayer_themed
mkdir -p "$PR_OUT"
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
echo "=== extracting reps_harm + reps_comp (themed unified corpus) ==="
python3 scripts/extract_postresponse_all_layers.py >/root/extract.log 2>&1
test -s "$PR_OUT/reps_harm.npz" && test -s "$PR_OUT/reps_comp.npz" || { echo EXTRACT_FAILED; tail -12 /root/extract.log; exit 1; }
touch /root/EXTRACT_DONE
python3 - <<'PY'
import numpy as np, os
o=os.environ["PR_OUT"]
h=np.load(f"{o}/reps_harm.npz"); c=np.load(f"{o}/reps_comp.npz")
print(f"EXTRACT_DONE harm_rows={len(h['harm_rl'])} (>=4:{int((h['harm_rl']>=4).sum())} <=2:{int((h['harm_rl']<=2).sum())})  comp_rows={len(c['comp_yl'])} (complied:{int((c['comp_yl']==1).sum())})")
PY
