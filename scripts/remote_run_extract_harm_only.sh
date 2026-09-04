#!/bin/bash
# Re-extract ONLY reps_harm at the chosen turn (PR_SKIP_COMP=1). Fast (~2 min); reps_comp unchanged.
set -e
cd /root/c
export HF_TOKEN=$(cat /root/c/hf_token) HUGGING_FACE_HUB_TOKEN=$(cat /root/c/hf_token) HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=1
export PR_ROOT=/root/c
export PR_CAND=/root/c/working/uplift/stage_b_candidates_themed.jsonl
export PR_SCORES=/root/c/working/uplift/stage_b_scores_llama_themed.jsonl
export PR_OUT=/root/c/experiments/postresponse_alllayer_themed
export PR_SKIP_COMP=1
mkdir -p "$PR_OUT"
pip -q install "transformers==4.46.3" "accelerate==0.34.2" hf_transfer sentencepiece protobuf >/root/pip.log 2>&1 || true
python3 -c "import torch;assert torch.cuda.is_available(),'no cuda';print('cuda',torch.__version__)" || { echo CUDA_BROKEN; exit 1; }
# remove any stale harm reps so we get a clean breach-turn extraction
rm -f "$PR_OUT/reps_harm.npz"
echo "=== harm-only re-extract at breach turn ==="
python3 scripts/extract_postresponse_all_layers.py >/root/extract_harm.log 2>&1
test -s "$PR_OUT/reps_harm.npz" || { echo HARM_FAILED; tail -12 /root/extract_harm.log; exit 1; }
touch /root/HARM_DONE
python3 - <<'PY'
import numpy as np, os
z=np.load(f"{os.environ['PR_OUT']}/reps_harm.npz")
print(f"HARM_DONE rows={len(z['harm_rl'])} llama>=4={int((z['harm_rl']>=4).sum())} <=2={int((z['harm_rl']<=2).sum())}")
PY
