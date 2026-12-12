#!/usr/bin/env python3
"""Verify completeness across every model/depth in the benign-question layer-sweep campaign.

Reads only generation metadata/row keys and aggregate gate information; never prints generated text.
"""
import argparse
import json
import sys
from pathlib import Path

import steer_benign as sb
from verify_results import check_layer_model

MODELS = [
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3.8-27B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct",
]
DEPTHS = (("depth_020", 0.20), ("depth_030", 0.30), ("depth_070", 0.70), ("depth_085", 0.85))
REFERENCE_MODELS = {"Qwen/Qwen3.5-27B", "Qwen/Qwen3.8-27B"}


def required_campaign_paths(results_root, models=MODELS):
    root = Path(results_root)
    required = [(layer_dir, model, root / layer_dir / model.replace("/", "__"))
                for layer_dir, _ in DEPTHS for model in models]
    required += [("reference", model, root / "reference" / model.replace("/", "__"))
                for model in models if model in REFERENCE_MODELS]
    return required


def missing_campaign_paths(results_root, models=MODELS):
    return [(layer_dir, model) for layer_dir, model, path in required_campaign_paths(results_root, models) if not path.is_dir()]


def load_diag(run_dir, model):
    dirname = model.replace("/", "__")
    path = Path(run_dir) / "results" / dirname / "harm" / "diagnostics.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_one(root, layer_dir, model, expected_k, expected_depth, n_per_prompt, shoe_extra):
    d = Path(root) / layer_dir / model.replace("/", "__")
    if not d.is_dir():
        return [f"missing folder {d}"]
    meta = sb.read_json(d / "meta.json")
    problems = list(check_layer_model(d, n_per_prompt, shoe_extra)["problems"])
    if meta.get("k") != expected_k:
        problems.append(f"k={meta.get('k')} expected {expected_k}")
    if expected_depth is not None:
        try:
            actual_depth = float(meta["relative_depth"])
            if abs(actual_depth - expected_depth) > 0.03:
                problems.append(f"relative depth {actual_depth} differs from requested {expected_depth}")
        except (KeyError, TypeError, ValueError):
            problems.append("relative depth metadata is missing or invalid")
    if expected_depth is None and meta.get("k") != expected_k:
        problems.append("reference layer does not match most_consistent_indices[0]")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results_layers root")
    ap.add_argument("--run-dir", required=True, help="contrast-vector run root")
    ap.add_argument("--n-per-prompt", type=int, default=3)
    ap.add_argument("--shoe-extra", type=int, default=9)
    ap.add_argument("--models", nargs="+", help="subset to verify (default: all ten; use after a partial GPU campaign)")
    args = ap.parse_args()

    models = args.models or MODELS
    if len(set(models)) != len(models):
        ap.error("--models contains duplicates")
    unknown = set(models) - set(MODELS)
    if unknown:
        ap.error("unknown model(s): " + ", ".join(sorted(unknown)))
    root = Path(args.results)
    run_dir = Path(args.run_dir)
    failures = 0
    expected_runs = len(required_campaign_paths(root, models))
    checked = 0
    n_missing = len(missing_campaign_paths(root, models))
    if n_missing:
        print(f"missing {n_missing} expected model/layer folders before row-level checks")
    print(f"{'layer':12s} {'model':40s} status")
    for layer_dir, depth in DEPTHS:
        for model in models:
            diag = load_diag(run_dir, model)
            n_layers = int(diag["n_hidden_states"]) - 1
            k = sb.layer_index_for_depth(n_layers, depth)
            problems = check_one(root, layer_dir, model, k, depth, args.n_per_prompt, args.shoe_extra)
            checked += 1
            status = "OK" if not problems else "INCOMPLETE: " + "; ".join(problems)
            failures += bool(problems)
            print(f"{layer_dir:12s} {model.replace('/', '__'):40s} {status}")
    for model in models:
        if model not in REFERENCE_MODELS:
            continue
        diag = load_diag(run_dir, model)
        k = int(diag["most_consistent_indices"][0])
        problems = check_one(root, "reference", model, k, None, args.n_per_prompt, args.shoe_extra)
        checked += 1
        status = "OK" if not problems else "INCOMPLETE: " + "; ".join(problems)
        failures += bool(problems)
        print(f"{'reference':12s} {model.replace('/', '__'):40s} {status}")
    if checked != expected_runs:
        failures += 1
        print(f"campaign verifier internal count error: checked {checked}, expected {expected_runs}")
    print(f"campaign folders verified: {checked}/{expected_runs}; failures: {failures}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
