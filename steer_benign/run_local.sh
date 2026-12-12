#!/usr/bin/env bash
# Run steer_benign.py once per model (one process each) with a throwaway Hugging Face cache, so only one
# model's weights are ever on disk. Usage: run_local.sh Qwen/Qwen3.5-0.8B meta-llama/Llama-3.2-1B-Instruct ...
# Python env: set PY to an interpreter with torch + transformers==5.22.2 (the version the vectors were built with).
set -u
PY="${PY:-/private/tmp/claude-501/-Users-julianquick-turnstile/8a26cd33-597c-470b-a641-e48b917ca02b/scratchpad/venv/bin/python}"
SCRATCH="${SCRATCH:-/private/tmp/claude-501/-Users-julianquick-turnstile/8a26cd33-597c-470b-a641-e48b917ca02b/scratchpad}"
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="${RUN:-/Users/julianquick/turnstile/contrast_vectors/runs/6qpddu086i6oyn}"
PAIRS="${PAIRS:-/Users/julianquick/turnstile/harmfulPairs/harmful_pairs.json}"
OUT="${OUT:-$HERE/results}"
mkdir -p "$OUT" "$SCRATCH/logs"
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
if [ "${LAYER_SWEEP:-0}" = "1" ]; then
  if [ "$#" -eq 0 ]; then
    echo "usage: LAYER_SWEEP=1 bash run_local.sh Qwen/Qwen3.5-0.8B ..."
    exit 2
  fi
  LAYER_OUT="${LAYER_OUT:-$HERE/results_layers}"
  if [ -f "$HOME/.hf_token" ]; then export HF_TOKEN="$(< "$HOME/.hf_token")"; fi
  "$PY" "$HERE/run_layer_sweep.py" --run-dir "$RUN" --pairs "$PAIRS" --out-dir "$LAYER_OUT" \
    --scratch "$SCRATCH/hf_layer_sweep" --device mps --models "$@"
  exit $?
fi
for M in "$@"; do
  TAG="$(echo "$M" | tr '/' '_')"
  export HF_HOME="$SCRATCH/hf_$TAG"
  echo "$(date +%T) START $M"
  HF_TOKEN="$(cat ~/.hf_token)" "$PY" "$HERE/steer_benign.py" --model "$M" --run-dir "$RUN" --pairs "$PAIRS" \
    --out-dir "$OUT" >> "$SCRATCH/logs/$TAG.log" 2>&1
  echo "$(date +%T) EXIT $? $M"
  rm -rf "$HF_HOME"
done
echo "$(date +%T) ALL_DONE"
