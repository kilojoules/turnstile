#!/usr/bin/env bash
# Pod-side campaign runner for the larger models (two GPUs). Run with nohup from the synced steer_benign/ directory:
#   nohup bash run_remote.sh > logs/campaign.out 2>&1 &
# Mid-size models run in parallel, one per GPU; the 70B runs afterwards on both GPUs (its weights are prefetched
# while the others run). Override the lists with MODELS_GPU0 / MODELS_GPU1 / MODELS_BOTH (space separated); an
# empty string means 'run nothing for that list' (the defaults apply only when the variable is unset).
# Needs ../contrast_vectors/runs/6qpddu086i6oyn and ../harmfulPairs/ next to steer_benign/ (the project sync provides them).
# HF_TOKEN must be in the environment (remote-kernels forwards it from .env.machine); it is never written to a file here.
#
# Outcome: the last lines say CAMPAIGN_OK or CAMPAIGN_INCOMPLETE (with the failed models), then ALL_DONE. A model that
# fails its instrument gate (exit code 3) or crashes is listed in logs/failed_models.txt; the campaign carries on with the
# other models, and the exit status is non-zero if anything failed or verify_results.py finds missing rows.
set -u
cd "$(dirname "$0")"
RUN="${RUN:-../contrast_vectors/runs/6qpddu086i6oyn}"
PAIRS="${PAIRS:-../harmfulPairs/harmful_pairs.json}"
OUT="${OUT:-./results}"
MODELS_GPU0="${MODELS_GPU0-Qwen/Qwen3.5-27B meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3.5-4B}"
MODELS_GPU1="${MODELS_GPU1-Qwen/Qwen3.8-27B Qwen/Qwen3.5-9B meta-llama/Llama-3.2-3B-Instruct}"
MODELS_BOTH="${MODELS_BOTH-meta-llama/Llama-3.1-70B-Instruct}"

if [ "${LAYER_SWEEP:-0}" = "1" ]; then
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "CAMPAIGN_INCOMPLETE missing HF_TOKEN"
    exit 2
  fi
  LAYER_OUT="${LAYER_OUT:-./results_layers}"
  mkdir -p "$LAYER_OUT/logs"
  MODELS_SWEEP="$MODELS_GPU0 $MODELS_GPU1 $MODELS_BOTH"
  echo "$(date +%T) START layer sweep for configured CUDA models"
  python run_layer_sweep.py --run-dir "$RUN" --pairs "$PAIRS" --out-dir "$LAYER_OUT" \
    --scratch /root/hf_layer_sweep --device cuda --models $MODELS_SWEEP
  SR=$?
  python verify_layer_campaign.py --results "$LAYER_OUT" --run-dir "$RUN" --models $MODELS_SWEEP > "$LAYER_OUT/logs/verify_campaign.txt" 2>&1
  SV=$?
  cat "$LAYER_OUT/logs/verify_campaign.txt"
  if [ "$SR" -eq 0 ] && [ "$SV" -eq 0 ]; then
    echo "$(date +%T) CAMPAIGN_OK"
    exit 0
  fi
  echo "$(date +%T) CAMPAIGN_INCOMPLETE runner=$SR campaign_verify=$SV"
  exit 1
fi

mkdir -p "$OUT" logs
: > logs/failed_models.txt
export TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=0

tag() { echo "$1" | tr '/' '_'; }
dirname_of() { echo "${1//\//__}"; }

# $1 = CUDA_VISIBLE_DEVICES, rest = models, run one after another. One HF cache per model, deleted after a clean exit
# (kept after a failure; the disk budget allows two kept 27B caches next to the 70B prefetch). Returns 1 if any model failed.
run_models() {
  local gpus="$1"; shift
  local m t rc worst=0
  for m in "$@"; do
    t="$(tag "$m")"
    echo "$(date +%T) START $m (gpus $gpus) free disk $(df -h /root | awk 'NR==2{print $4}')"
    HF_HOME="/root/hf_$t" CUDA_VISIBLE_DEVICES="$gpus" python steer_benign.py --model "$m" --run-dir "$RUN" \
      --pairs "$PAIRS" --out-dir "$OUT" --device cuda >> "logs/$t.log" 2>&1
    rc=$?
    echo "$(date +%T) EXIT $rc $m"
    if [ "$rc" -eq 0 ]; then
      rm -rf "/root/hf_$t"
    else
      echo "$m exit=$rc" >> logs/failed_models.txt
      worst=1
    fi
  done
  return $worst
}

# Download weights (not the duplicate original/ checkpoints) into the cache the later run will use. Returns 1 on failure.
prefetch() {
  local m t rc worst=0
  for m in "$@"; do
    t="$(tag "$m")"
    echo "$(date +%T) PREFETCH $m"
    HF_HOME="/root/hf_$t" python - "$m" >> "logs/prefetch_$t.log" 2>&1 <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "chat_template*"],
                  ignore_patterns=["original/*"])
print("prefetch done", sys.argv[1])
PY
    rc=$?
    echo "$(date +%T) PREFETCH_EXIT $rc $m"
    if [ "$rc" -ne 0 ]; then worst=1; fi
  done
  return $worst
}

prefetch $MODELS_BOTH &
PF=$!
run_models 0 $MODELS_GPU0 &
W0=$!
run_models 1 $MODELS_GPU1 &
W1=$!
wait "$W0"; S0=$?
wait "$W1"; S1=$?
wait "$PF"; SP=$?
echo "$(date +%T) PHASE1_DONE gpu0=$S0 gpu1=$S1 prefetch=$SP"
run_models 0,1 $MODELS_BOTH
S2=$?

ALL_DIRS=""
for m in $MODELS_GPU0 $MODELS_GPU1 $MODELS_BOTH; do ALL_DIRS="$ALL_DIRS $(dirname_of "$m")"; done
python verify_results.py --results "$OUT" --models $ALL_DIRS > logs/verify.txt 2>&1
SV=$?
cat logs/verify.txt
if [ "$S0" -eq 0 ] && [ "$S1" -eq 0 ] && [ "$S2" -eq 0 ] && [ "$SV" -eq 0 ]; then
  echo "$(date +%T) CAMPAIGN_OK"
else
  echo "$(date +%T) CAMPAIGN_INCOMPLETE gpu0=$S0 gpu1=$S1 big=$S2 prefetch=$SP verify=$SV failed: $(tr '\n' ';' < logs/failed_models.txt)"
fi
echo "$(date +%T) ALL_DONE"
exit $(( S0 | S1 | S2 | SV ))
