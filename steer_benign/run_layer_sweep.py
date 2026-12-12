#!/usr/bin/env python3
"""Run the benign-question layer sweep, reusing a model cache across its layers.

Logs contain harness diagnostics only; generated answers remain in results_layers/*/gen.jsonl.
This runner never provisions, stops, or deletes a GPU machine.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import steer_benign as sb

DEPTHS = (("depth_020", 0.20), ("depth_030", 0.30), ("depth_070", 0.70), ("depth_085", 0.85))
REFERENCE_MODELS = {"Qwen/Qwen3.5-27B", "Qwen/Qwen3.8-27B"}
RUNNER = Path(__file__).resolve().with_name("steer_benign.py")


def tag(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def run_one(args, model, layer_name, layer_arg, env, log_path):
    out_dir = Path(args.out_dir) / layer_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(RUNNER),
        "--model", model,
        "--run-dir", str(Path(args.run_dir).resolve()),
        "--pairs", str(Path(args.pairs).resolve()),
        "--out-dir", str(out_dir),
        "--device", args.device,
        "--layer-sweep",
        *layer_arg,
    ]
    started = time.monotonic()
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab", buffering=0) as log:
        log.write((f"\n=== START {model} {layer_name} at {time.strftime('%Y-%m-%dT%H:%M:%S%z')} ===\n").encode())
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        log.write((f"=== EXIT {result.returncode} elapsed={time.monotonic()-started:.1f}s ===\n").encode())
    return result.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="contrast-vector run root")
    ap.add_argument("--pairs", required=True, help="harmful_pairs.json used for the existing hook/NLL check")
    ap.add_argument("--out-dir", required=True, help="results_layers root")
    ap.add_argument("--scratch", required=True, help="temporary Hugging Face cache root; one model cache at a time")
    ap.add_argument("--logs-dir", help="default: <out-dir>/logs/layer-sweep")
    ap.add_argument("--models", nargs="+", required=True, help="explicit model list; prevents accidentally loading all models on one device")
    ap.add_argument("--device", choices=("cuda", "mps"), required=True)
    ap.add_argument("--cuda-devices", default="0", help="visible device(s) for models below 70B")
    ap.add_argument("--large-cuda-devices", default="0,1", help="visible device(s) for the 70B model")
    ap.add_argument("--retries", type=int, default=1, help="retry a failed layer once, except on gate/device errors (3/4)")
    ap.add_argument("--keep-cache", action="store_true", help="keep a model's HF cache after all its runs succeed")
    args = ap.parse_args()

    if args.retries < 0:
        ap.error("--retries must be nonnegative")
    if len(set(args.models)) != len(args.models):
        ap.error("--models contains duplicates")
    out_root = Path(args.out_dir).resolve()
    scratch_root = Path(args.scratch).resolve()
    logs_root = Path(args.logs_dir).resolve() if args.logs_dir else out_root / "logs" / "layer-sweep"
    logs_root.mkdir(parents=True, exist_ok=True)
    Path(args.run_dir).resolve().is_dir() or ap.error(f"missing --run-dir: {args.run_dir}")
    Path(args.pairs).resolve().is_file() or ap.error(f"missing --pairs: {args.pairs}")

    failures = []
    for model in args.models:
        dirname = model.replace("/", "__")
        diag_path = Path(args.run_dir) / "results" / dirname / "harm" / "diagnostics.json"
        if not diag_path.is_file():
            failures.append((model, "diagnostics missing"))
            print(f"FAIL {model}: diagnostics missing")
            continue
        diag = json.load(open(diag_path, encoding="utf-8"))
        n_layers = int(diag["n_hidden_states"]) - 1
        original_k = int(diag["most_consistent_indices"][0])
        cache_dir = scratch_root / tag(model)
        cache_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(HF_HOME=str(cache_dir), TOKENIZERS_PARALLELISM="false")
        if args.device == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = args.large_cuda_devices if "70B" in model else args.cuda_devices
        print(f"MODEL {model} layers={n_layers} original_k={original_k}")

        runs = [(name, ["--layer-depth", f"{depth:.2f}"]) for name, depth in DEPTHS]
        if model in REFERENCE_MODELS:
            runs.append(("reference", ["--layer-index", str(original_k)]))

        for layer_name, layer_arg in runs:
            log_path = logs_root / f"{tag(model)}__{layer_name}.log"
            rc = 0
            for attempt in range(args.retries + 1):
                rc = run_one(args, model, layer_name, layer_arg, env, log_path)
                print(f"  {layer_name}: attempt={attempt + 1} exit={rc}; log={log_path}")
                if rc == 0 or rc in (3, 4) or attempt == args.retries:
                    break
                print(f"  retrying {model} {layer_name} once after exit={rc}")
            if rc:
                failures.append((model, f"{layer_name} exit={rc}"))
                print(f"  kept cache for failed model {model} to support an inexpensive resume")
                print("CAMPAIGN_INCOMPLETE " + "; ".join(f"{m}: {why}" for m, why in failures))
                return 1
        if not args.keep_cache:
            shutil.rmtree(cache_dir, ignore_errors=False)
            print(f"  removed completed model cache for {model}")

    if failures:
        print("CAMPAIGN_INCOMPLETE " + "; ".join(f"{m}: {why}" for m, why in failures))
        return 1
    print(f"CAMPAIGN_RUNS_OK models={len(args.models)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
