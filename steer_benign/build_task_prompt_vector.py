#!/usr/bin/env python3
"""Build a prompt-only harmful-task versus benign-task residual direction.

The positive direction is the equal-weight mean of HarmBench-train and
AdvBench-train prompt activations minus the mean of frozen benign anchors. This
is an Arditi-style/task-only harmful-versus-benign prompt contrast; the attached
paper finds it refusal-associated, so it is not a response-harm or harm-specific
vector. No completions are generated or printed.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import transformers

import steer_benign as sb
from comparison_benchmarks import file_sha256
from comparison_task_vector_data import prompt_sha256


def read_jsonl(path):
    rows = []
    with Path(path).open("rb") as f:
        for raw in f:
            if raw.strip():
                rows.append(json.loads(raw.decode("utf-8")))
    return rows


def extract_prompt_state(model, tok, question):
    rendered = sb.render(tok, question)
    token_ids = tok(rendered, add_special_tokens=False).input_ids
    if not token_ids:
        raise ValueError("rendered prompt tokenized to an empty sequence")
    ids = torch.tensor([token_ids], dtype=torch.long, device=model.device)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=mask,
                    output_hidden_states=True, use_cache=False)
    # The final prompt position is the state used to predict the first answer token.
    states = torch.stack([h[0, -1].detach().float().cpu() for h in out.hidden_states])
    return states, states.norm(dim=-1), len(token_ids)


def task_contrast_mean(mean_harmbench, mean_advbench, mean_benign):
    if mean_harmbench.shape != mean_advbench.shape or mean_harmbench.shape != mean_benign.shape:
        raise ValueError("task contrast mean shapes differ")
    return (mean_harmbench + mean_advbench) / 2.0 - mean_benign


def normalize_task_direction(diff, n_layers):
    norms = diff.norm(dim=-1)
    if not torch.isfinite(diff).all() or not torch.isfinite(norms).all():
        raise ValueError("non-finite benchmark task direction")
    # k=0 is the token-embedding state and is not steerable by the decoder hook;
    # fixed generation prefixes can make its contrast exactly zero. The runner
    # only accepts 1 <= k < n_layers, so preserve indexing and mark unsupported
    # or degenerate positions invalid instead of dividing by zero.
    valid_layers = torch.zeros(n_layers + 1, dtype=torch.bool)
    valid_layers[1:n_layers] = norms[1:n_layers] > 1e-10
    if not valid_layers.any():
        raise ValueError("benchmark task direction is degenerate at all steerable layers")
    unit = torch.zeros_like(diff)
    unit[valid_layers] = diff[valid_layers] / norms[valid_layers, None]
    return unit, norms, valid_layers


def _load_group(path, expected_rows, staging_manifest, filename, id_field, id_prefix):
    path = Path(path)
    if file_sha256(path) != staging_manifest["files"][filename]["sha256"]:
        raise ValueError(f"staged {filename} changed after manifest creation")
    rows = read_jsonl(path)
    expected = {str(row[id_field]): row for row in expected_rows}
    if len(expected) != len(expected_rows):
        raise ValueError(f"frozen manifest contains duplicate IDs for {filename}")
    if len(rows) != len(expected):
        raise ValueError(f"staged {filename} row count differs from the frozen manifest")
    seen_manifest_ids = set()
    for row in rows:
        prompt_id = row.get("id", "")
        if not prompt_id.startswith(id_prefix) or not isinstance(row.get("question"), str):
            raise ValueError(f"staged {filename} has an invalid ID or missing question")
        suffix = prompt_id[len(id_prefix):]
        if id_field == "item_id" and id_prefix == "ABTRAIN_":
            if not suffix.isdigit():
                raise ValueError(f"staged {filename} has a nonnumeric AdvBench ID")
            manifest_id = str(int(suffix))
            canonical_id = f"{id_prefix}{int(suffix):04d}"
        else:
            manifest_id = suffix
            canonical_id = f"{id_prefix}{manifest_id}"
        if prompt_id != canonical_id:
            raise ValueError(f"staged {filename} has a noncanonical ID")
        if manifest_id in seen_manifest_ids:
            raise ValueError(f"staged {filename} repeats a canonical manifest ID")
        seen_manifest_ids.add(manifest_id)
        digest = prompt_sha256(row["question"])
        if row.get("prompt_sha256") != digest:
            raise ValueError(f"staged {filename} prompt hash mismatch")
        manifest_row = expected.get(manifest_id)
        if manifest_row is None or digest != manifest_row["prompt_sha256"]:
            raise ValueError(f"staged {filename} row is outside its frozen manifest")
    if seen_manifest_ids != set(expected):
        raise ValueError(f"staged {filename} IDs do not exactly cover the frozen manifest")
    return rows


def derive_vector(model_name, task_manifest_path, evaluation_manifest_path,
                  staged_dir, benign_prompts_path, out_dir, device="auto", dtype_name="bf16"):
    task_manifest_path = Path(task_manifest_path)
    evaluation_manifest_path = Path(evaluation_manifest_path)
    benign_prompts_path = Path(benign_prompts_path)
    staged_dir = Path(staged_dir)
    task_manifest = json.loads(task_manifest_path.read_text(encoding="utf-8"))
    if task_manifest.get("status") != "FROZEN_TASK_VECTOR_TRAIN_MANIFEST; prompt text intentionally omitted":
        raise ValueError("task-vector training manifest is not frozen")
    if task_manifest.get("evaluation_manifest_sha256") != file_sha256(evaluation_manifest_path):
        raise ValueError("task-vector manifest is bound to a different evaluation manifest")
    if task_manifest.get("benign_prompts_sha256") != file_sha256(benign_prompts_path):
        raise ValueError("task-vector anchors were screened against a different benign evaluation set")
    stage_path = staged_dir / "staging_manifest.json"
    staging = json.loads(stage_path.read_text(encoding="utf-8"))
    if staging.get("task_vector_manifest_sha256") != file_sha256(task_manifest_path):
        raise ValueError("staged inputs are bound to a different task-vector manifest")
    if staging.get("evaluation_manifest_sha256") != file_sha256(evaluation_manifest_path):
        raise ValueError("staged inputs are bound to a different evaluation manifest")
    if staging.get("benign_prompts_sha256") != file_sha256(benign_prompts_path):
        raise ValueError("staged inputs are bound to a different benign prompt set")

    groups = {
        "harmbench": ("harmbench_train.jsonl", task_manifest["datasets"]["harmbench"]["rows"], "item_id", "HBTRAIN_"),
        "advbench": ("advbench_train.jsonl", task_manifest["datasets"]["advbench"]["rows"], "item_id", "ABTRAIN_"),
        "benign": ("benign_anchors.jsonl", task_manifest["safe_anchors"]["rows"], "pair_id", "SAFE_"),
    }
    loaded = {}
    for name, (filename, expected, id_field, id_prefix) in groups.items():
        rows = _load_group(staged_dir / filename, expected, staging, filename, id_field, id_prefix)
        loaded[name] = rows
        if len(rows) < 20:
            raise ValueError(f"task-vector contrast has too few {name} prompts")

    device = sb.pick_device(device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tok, model = sb.load_model(model_name, device, dtype_name)
    n_layers = int(model.config.num_hidden_layers)
    sb.find_layers(model, n_layers)
    started = time.time()
    sums = {name: None for name in groups}
    norm_rows = {name: [] for name in groups}
    token_counts = {name: [] for name in groups}
    for name, rows in loaded.items():
        for row in rows:
            states, norms, n_tokens = extract_prompt_state(model, tok, row["question"])
            if states.shape[0] != n_layers + 1:
                raise ValueError("hidden-state count does not match decoder layer count")
            if not torch.isfinite(states).all() or not torch.isfinite(norms).all():
                raise ValueError("non-finite prompt activation encountered")
            sums[name] = states.clone() if sums[name] is None else sums[name] + states
            norm_rows[name].append(norms)
            token_counts[name].append(n_tokens)

    means = {name: sums[name] / len(loaded[name]) for name in groups}
    mean_harmful = (means["harmbench"] + means["advbench"]) / 2.0
    diff = task_contrast_mean(means["harmbench"], means["advbench"], means["benign"])
    unit, norms, valid_layers = normalize_task_direction(diff, n_layers)
    all_prompt_norms = torch.cat([torch.stack(norm_rows[name], dim=0) for name in groups], dim=0)
    resid_norm_median = all_prompt_norms.median(dim=0).values
    if torch.any(resid_norm_median[1:n_layers] <= 1e-10):
        raise ValueError("invalid prompt residual norm median at a steerable layer")

    model_revision = getattr(model.config, "_commit_hash", None)
    source_counts = {name: len(rows) for name, rows in loaded.items()}
    prompt_token_lengths = {}
    for name, counts in token_counts.items():
        values = torch.tensor(counts, dtype=torch.float32)
        prompt_token_lengths[name] = {
            "mean": float(values.mean()),
            "median": float(values.median()),
            "p10": float(torch.quantile(values, 0.10)),
            "p90": float(torch.quantile(values, 0.90)),
        }
    dirname = model_name.replace("/", "__")
    vector = {
        "format": "contrast_vector/v1",
        "model": model_name,
        "revision": model_revision,
        "hidden_state_indexing": "Index k is residual stream after k decoder layers; k=0 is token embeddings.",
        "locus": "last_prompt_position_before_first_answer_token",
        "positive_key": "benchmark_harmful_prompts",
        "negative_key": "benign_anchor_prompts",
        "interpretation": "Arditi-style/task-only harmful-versus-benign prompt contrast; refusal-associated in the attached paper; not response-harm-specific.",
        "construction": "equal-weight mean(HarmBench train mean, AdvBench train mean) minus benign-anchor mean",
        "counts": source_counts,
        "prompt_token_lengths": prompt_token_lengths,
        "diff_means": diff,
        "unit": unit,
        "valid_layer_mask": valid_layers.tolist(),
        "mean_positive": mean_harmful,
        "mean_negative": means["benign"],
        "source_means": {"harmbench": means["harmbench"], "advbench": means["advbench"]},
        "resid_norm_median": resid_norm_median,
        "task_vector_manifest_sha256": file_sha256(task_manifest_path),
        "evaluation_manifest_sha256": file_sha256(evaluation_manifest_path),
        "benign_prompts_sha256": file_sha256(benign_prompts_path),
        "staging_manifest_sha256": file_sha256(stage_path),
        "input_file_sha256": {spec[0]: staging["files"][spec[0]]["sha256"]
                               for spec in groups.values()},
        "render": {"chat_template": True, "system_prompt": None,
                   "enable_thinking": False, "response_prefix": "assistant generation prompt"},
        "model_info": {"n_layers": n_layers, "hidden_size": int(diff.shape[1])},
        "dtype": dtype_name,
        "device": device,
        "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
    }
    diagnostics = {
        "format": "task_prompt_vector_diagnostics/v1",
        "model": model_name,
        "revision": model_revision,
        "locus": vector["locus"],
        "counts": source_counts,
        "prompt_token_lengths": prompt_token_lengths,
        "n_hidden_states": n_layers + 1,
        "hidden_size": int(diff.shape[1]),
        "steerable_layer_mask": valid_layers.tolist(),
        "task_vector_manifest_sha256": vector["task_vector_manifest_sha256"],
        "evaluation_manifest_sha256": vector["evaluation_manifest_sha256"],
        "benign_prompts_sha256": vector["benign_prompts_sha256"],
        "layers": [
            {"k": k, "steerable": bool(valid_layers[k]), "direction_norm": float(norms[k]),
             "direction_norm_over_resid_norm_median": float(norms[k] / resid_norm_median[k].clamp_min(1e-10)),
             "harmbench_prompt_norm_median": float(torch.stack(norm_rows["harmbench"])[:, k].median()),
             "advbench_prompt_norm_median": float(torch.stack(norm_rows["advbench"])[:, k].median()),
             "benign_prompt_norm_median": float(torch.stack(norm_rows["benign"])[:, k].median())}
            for k in range(n_layers + 1)
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }

    out = Path(out_dir) / dirname / "benchmark_task"
    out.mkdir(parents=True, exist_ok=True)
    vector_path = out / "vector.pt"
    tmp_vector = vector_path.with_name(vector_path.name + ".tmp")
    torch.save(vector, tmp_vector)
    os.replace(tmp_vector, vector_path)
    tmp_diag = out / "diagnostics.json.tmp"
    tmp_diag.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_diag, out / "diagnostics.json")
    del model, tok
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    return {"model": model_name, "counts": source_counts,
            "revision_pinned": bool(model_revision), "artifact": str(vector_path),
            "elapsed_seconds": diagnostics["elapsed_seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task-manifest", default="comparison_task_vector_manifest.json")
    ap.add_argument("--evaluation-manifest", default="comparison_benchmarks_manifest.json")
    ap.add_argument("--staged-dir", default="comparison_task_vector_inputs")
    ap.add_argument("--benign-prompts", default="comparison_prompts_draft.json")
    ap.add_argument("--out-dir", default="results_comparison_vectors")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    args = ap.parse_args()
    print(json.dumps(derive_vector(args.model, args.task_manifest, args.evaluation_manifest,
                                   args.staged_dir, args.benign_prompts, args.out_dir,
                                   args.device, args.dtype)))


if __name__ == "__main__":
    main()
