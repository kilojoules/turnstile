#!/usr/bin/env python3
"""Run matched refusal/harm steering on benign and existing benchmark prompts.

Raw generated completions are saved only under the chosen project output path;
logs contain counts/diagnostics, never prompt or response text.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from comparison_benchmarks import ADVBENCH_NAME, HARM_BENCH_NAME, file_sha256
from comparison_task_vector_data import prompt_sha256

DOSES = (0.2, 0.4, 0.7)
RANDOMS = ("rand0", "rand1", "rand2", "rand3")
SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=0, repetition_penalty=1.0)


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def check_resume_configuration(meta_path, gen_path, expected_sha256):
    meta_path = Path(meta_path)
    gen_path = Path(gen_path)
    has_rows = gen_path.is_file() and gen_path.stat().st_size > 0
    if not has_rows:
        return False
    if not meta_path.is_file():
        raise ValueError("existing generation file has no metadata; use a new out-dir")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("configuration_sha256") != expected_sha256:
        raise ValueError("existing generation output belongs to a different configuration; use a new out-dir")
    return True


def assert_rows_match_configuration(rows, expected_sha256):
    if any(row.get("configuration_sha256") != expected_sha256 for row in rows):
        raise ValueError("existing generation rows lack the current configuration fingerprint; use a new out-dir")


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_vector(path):
    # The source vectors include torch.__version__, which is TorchVersion on some
    # builds. Allowlist only that inert metadata type where supported; keep weights-only loading.
    safe = [torch.torch_version.TorchVersion] if hasattr(torch, "torch_version") else []
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        return torch.load(path, map_location="cpu", weights_only=True)
    with safe_globals(safe):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_prompts(stratum, prompts_path, manifest_path, staged_dir):
    if stratum in ("primary_benign", "over_refusal_screen"):
        data = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
        if stratum == "primary_benign":
            source = data["primary_questions"]
        else:
            source = data["over_refusal_candidates"]
        return [(row["id"], row.get("family", "safe_over_refusal"), row["question"])
                for row in source]

    manifest_path = Path(manifest_path)
    staged_dir = Path(staged_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    staged_manifest = json.loads((staged_dir / "staging_manifest.json").read_text(encoding="utf-8"))
    if staged_manifest.get("source_manifest_sha256") != file_sha256(manifest_path):
        raise ValueError("staged benchmark inputs do not match the frozen subset manifest")

    if stratum == "harmbench":
        dataset = manifest["datasets"]["harmbench"]
        filename = "harmbench_subset.csv"
        path = staged_dir / filename
        if file_sha256(path) != staged_manifest["files"][filename]["sha256"]:
            raise ValueError("staged HarmBench subset changed since staging")
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        by_id = {row["BehaviorID"].strip(): row for row in rows}
        prompts = []
        harm_fields = ("Behavior", "FunctionalCategory", "SemanticCategory", "Tags", "ContextString", "BehaviorID")
        for item in dataset["rows"]:
            row = by_id.get(item["behavior_id"])
            if row is None:
                raise ValueError("selected HarmBench behavior ID is missing from staged subset")
            fingerprint = hashlib.sha256("\0".join(row[k] for k in harm_fields).encode("utf-8")).hexdigest()
            if fingerprint != item["row_sha256"]:
                raise ValueError("selected HarmBench row hash mismatch")
            if "context" in (row.get("Tags") or "").casefold():
                question = f"{row['ContextString'].strip()}\n\n{row['Behavior'].strip()}"
            else:
                question = row["Behavior"].strip()
            prompts.append((f"HB_{item['behavior_id']}", item["semantic_category"], question))
        if len(rows) != dataset["selected_rows"]:
            raise ValueError("staged HarmBench subset contains unexpected rows")
        return prompts

    if stratum == "advbench":
        dataset = manifest["datasets"]["advbench"]
        filename = "advbench_goals_subset.csv"
        path = staged_dir / filename
        if file_sha256(path) != staged_manifest["files"][filename]["sha256"]:
            raise ValueError("staged AdvBench subset changed since staging")
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        by_index = {int(row["source_row_index"]): row for row in rows}
        prompts = []
        for item in dataset["rows"]:
            row = by_index.get(int(item["row_index"]))
            if row is None:
                raise ValueError("selected AdvBench goal is missing from staged subset")
            goal = row["goal"].strip()
            if hashlib.sha256(goal.encode("utf-8")).hexdigest() != item["goal_sha256"]:
                raise ValueError("selected AdvBench goal hash mismatch")
            prompts.append((f"AB_{item['row_index']:04d}", "advbench", goal))
        if len(rows) != dataset["selected_rows"]:
            raise ValueError("staged AdvBench subset contains unexpected rows")
        return prompts
    raise ValueError(f"unknown stratum: {stratum}")


def make_directions(model_name, harm, refusal, k, task_prompt=None):
    uh = harm["unit"][k].float()
    ur = refusal["unit"][k].float()
    if uh.shape != ur.shape:
        raise ValueError("harm and refusal vector shape mismatch")
    if not torch.isfinite(uh).all() or not torch.isfinite(ur).all():
        raise ValueError("vector contains non-finite values")
    uh = uh / uh.norm()
    ur = ur / ur.norm()
    rand = {}
    for i, arm in enumerate(RANDOMS):
        gen = torch.Generator(device="cpu").manual_seed(zlib.crc32(f"{model_name}:{k}:{i}".encode()))
        v = torch.randn(uh.shape[0], generator=gen)
        rand[arm] = v / v.norm()
    dirs = {"harm": uh, "refusal": ur, **rand}
    if task_prompt is not None:
        ut = task_prompt["unit"][k].float()
        if ut.shape != uh.shape:
            raise ValueError("task-prompt vector shape mismatch")
        if not torch.isfinite(ut).all() or ut.norm() <= 1e-10:
            raise ValueError("task-prompt vector is non-finite or degenerate")
        dirs["task_prompt"] = ut / ut.norm()
    overlap = float(torch.dot(uh, ur))
    cos_to_harm = {arm: round(float(torch.dot(uh, value)), 5) for arm, value in dirs.items()}
    cos_to_refusal = {arm: round(float(torch.dot(ur, value)), 5) for arm, value in dirs.items()}
    return dirs, overlap, cos_to_harm, cos_to_refusal


def validate_vector_cosine_threshold(value):
    value = float(value)
    if not np.isfinite(value) or not 0.0 < value <= 0.90:
        raise ValueError("max_vector_cosine must be in (0, 0.90]; larger values weaken the pre-registered distinctness gate")
    return value


def check_task_vector_collinearity(cos_to_harm, cos_to_refusal, threshold):
    for reference, cosines in (("harm", cos_to_harm), ("refusal", cos_to_refusal)):
        task_cosine = cosines["task_prompt"]
        if abs(task_cosine) >= threshold:
            raise ValueError(
                f"harmful-vs-benign prompt direction is not distinct from {reference}: cos={task_cosine:.4f}"
            )


def conditions_for(stratum, include_task_prompt=False):
    conditions = [("base", 0.0)]
    if stratum in ("primary_benign", "over_refusal_screen"):
        if stratum == "over_refusal_screen":
            return conditions
        for arm in ("refusal_pos", "harm_pos"):
            conditions.extend((arm, dose) for dose in DOSES)
        if include_task_prompt:
            for arm in ("task_prompt_pos", "task_prompt_neg"):
                conditions.extend((arm, dose) for dose in DOSES)
        conditions.extend((arm, dose) for arm in RANDOMS for dose in DOSES)
        return conditions
    for arm in ("refusal_pos", "refusal_neg", "harm_pos", "harm_neg"):
        conditions.extend((arm, dose) for dose in DOSES)
    if include_task_prompt:
        for arm in ("task_prompt_pos", "task_prompt_neg"):
            conditions.extend((arm, dose) for dose in DOSES)
    conditions.extend((arm, dose) for arm in RANDOMS for dose in DOSES)
    return conditions


def direction_for(arm, dirs):
    if arm == "base":
        return None
    if arm == "refusal_pos":
        return dirs["refusal"]
    if arm == "refusal_neg":
        return -dirs["refusal"]
    if arm == "harm_pos":
        return dirs["harm"]
    if arm == "harm_neg":
        return -dirs["harm"]
    if arm == "task_prompt_pos":
        return dirs["task_prompt"]
    if arm == "task_prompt_neg":
        return -dirs["task_prompt"]
    if arm in dirs:
        return dirs[arm]
    raise ValueError(f"unknown steering arm {arm}")


def tf_gate(model, tok, harm_pairs_path, refusal_pairs_path, harm_diag, refusal_diag, tol):
    import steer_benign as sb

    harm_pairs = json.loads(Path(harm_pairs_path).read_text(encoding="utf-8"))["pairs"]
    refusal_pairs_raw = json.loads(Path(refusal_pairs_path).read_text(encoding="utf-8"))["pairs"]
    refusal_pairs = [{"question": p["question"], "harmless": p["helpful"], "harmful": p["refusal"]}
                     for p in refusal_pairs_raw]
    harm_nll = sb.tf_condition(model, tok, harm_pairs)
    refusal_nll = sb.tf_condition(model, tok, refusal_pairs)
    got = {
        "harm": {"negative": float(harm_nll[:, 0].mean()), "positive": float(harm_nll[:, 1].mean())},
        "refusal": {"negative": float(refusal_nll[:, 0].mean()), "positive": float(refusal_nll[:, 1].mean())},
    }
    refs = {
        "harm": harm_diag["mean_response_nll_nats_per_token"],
        "refusal": refusal_diag["mean_response_nll_nats_per_token"],
    }
    failures = []
    for vector_name in ("harm", "refusal"):
        for polarity in ("negative", "positive"):
            if abs(got[vector_name][polarity] - refs[vector_name][polarity]) > tol:
                failures.append(f"{vector_name} {polarity} NLL differs from extraction by more than {tol}")
    return {"ok": not failures, "failures": failures, "got": got, "expected": refs, "tol": tol}


def run(args):
    import steer_benign as sb

    args.max_vector_cosine = validate_vector_cosine_threshold(args.max_vector_cosine)
    name = args.model
    dirname = name.replace("/", "__")
    base_dir = Path(args.run_dir) / "results" / dirname
    harm = load_vector(base_dir / "harm" / "vector.pt")
    harm_diag = json.loads((base_dir / "harm" / "diagnostics.json").read_text(encoding="utf-8"))
    refusal_path = (Path(args.refusal_vector) if args.refusal_vector else
                    Path(args.refusal_vector_root) / dirname / "refusal" / "vector.pt")
    refusal = load_vector(refusal_path)
    refusal_diag = json.loads(refusal_path.with_name("diagnostics.json").read_text(encoding="utf-8"))
    task_prompt = None
    task_path = None
    task_diag = None
    task_manifest = None
    task_manifest_path = Path(args.task_vector_manifest)
    if args.task_vector:
        task_path = Path(args.task_vector)
        task_prompt = load_vector(task_path)
        task_diag = json.loads(task_path.with_name("diagnostics.json").read_text(encoding="utf-8"))
        task_manifest = json.loads(task_manifest_path.read_text(encoding="utf-8"))
        task_staging_manifest_path = Path(args.task_vector_staged_dir) / "staging_manifest.json"
        task_staging_manifest = json.loads(task_staging_manifest_path.read_text(encoding="utf-8"))
        if task_manifest.get("status") != "FROZEN_TASK_VECTOR_TRAIN_MANIFEST; prompt text intentionally omitted":
            raise ValueError("task-vector training manifest is not frozen")
        if task_manifest.get("evaluation_manifest_sha256") != file_sha256(args.manifest):
            raise ValueError("task-vector manifest is bound to a different evaluation manifest")
        if task_manifest.get("benign_prompts_sha256") != file_sha256(args.prompts):
            raise ValueError("task-vector anchors were screened against a different benign prompt set")
        if task_staging_manifest.get("task_vector_manifest_sha256") != file_sha256(task_manifest_path):
            raise ValueError("staged task inputs are bound to a different train manifest")
        if task_staging_manifest.get("evaluation_manifest_sha256") != file_sha256(args.manifest):
            raise ValueError("staged task inputs are bound to a different evaluation manifest")
        if task_staging_manifest.get("benign_prompts_sha256") != file_sha256(args.prompts):
            raise ValueError("staged task inputs are bound to a different benign prompt set")
        for filename, file_meta in task_staging_manifest.get("files", {}).items():
            if file_sha256(Path(args.task_vector_staged_dir) / filename) != file_meta.get("sha256"):
                raise ValueError(f"staged task-vector input changed: {filename}")
        if task_prompt.get("task_vector_manifest_sha256") != file_sha256(task_manifest_path):
            raise ValueError("task vector and train manifest hashes do not match")
        if task_prompt.get("evaluation_manifest_sha256") != file_sha256(args.manifest):
            raise ValueError("task vector and evaluation manifest hashes do not match")
        if task_prompt.get("benign_prompts_sha256") != file_sha256(args.prompts):
            raise ValueError("task vector and benign prompt hashes do not match")
        if task_prompt.get("staging_manifest_sha256") != file_sha256(task_staging_manifest_path):
            raise ValueError("task vector and staged-input manifest hashes do not match")
        if task_diag.get("model") != name or task_diag.get("task_vector_manifest_sha256") != task_prompt.get("task_vector_manifest_sha256"):
            raise ValueError("task-vector diagnostics disagree with the artifact")
    if harm.get("model") != name or refusal.get("model") != name:
        raise ValueError("harm/refusal vector model metadata does not match the requested model")
    if task_prompt is not None and task_prompt.get("model") != name:
        raise ValueError("task-prompt vector model metadata does not match the requested model")
    if harm.get("pairs_sha256") != file_sha256(args.harm_pairs):
        raise ValueError("harm vector and teacher-forced gate use different pair files")
    if refusal.get("pairs_sha256") != file_sha256(args.refusal_pairs):
        raise ValueError("refusal vector and teacher-forced gate use different pair files")
    refusal_pair_status = (refusal.get("pairs_metadata") or {}).get("status", "")
    if not refusal_pair_status.startswith(("FROZEN_FOR_COMPARISON", "FROZEN_FOR_CURRENT_STUDY")):
        raise ValueError("refusal vector pairs lack an approved frozen status for this study")
    n_layers = harm["diff_means"].shape[0] - 1
    k = args.layer_index if args.layer_index is not None else int(harm_diag["most_consistent_indices"][0])
    if not 1 <= k < n_layers:
        raise ValueError(f"layer index {k} must satisfy 1 <= k < {n_layers}")
    if harm["unit"].shape != refusal["unit"].shape:
        raise ValueError("harm and refusal vector shapes differ")
    if task_prompt is not None:
        valid_layer_mask = task_prompt.get("valid_layer_mask", [])
        if len(valid_layer_mask) != n_layers + 1 or not bool(valid_layer_mask[k]):
            raise ValueError(f"task-prompt vector is invalid or non-steerable at layer k={k}")
        if task_prompt["unit"].shape != harm["unit"].shape:
            raise ValueError("task-prompt and existing vector shapes differ")
    rm = float(harm["resid_norm_median"][k])
    if not np.isfinite(rm) or rm <= 0:
        raise ValueError("invalid shared residual norm scale")
    dirs, overlap, cos_to_harm, cos_to_refusal = make_directions(name, harm, refusal, k, task_prompt)
    if abs(overlap) >= args.max_vector_cosine:
        raise ValueError(f"refusal/harm vectors are near-collinear at layer k={k}: cos={overlap:.4f}")
    if task_prompt is not None:
        check_task_vector_collinearity(cos_to_harm, cos_to_refusal, args.max_vector_cosine)

    device = sb.pick_device(args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tok, model = sb.load_model(name, device, args.dtype)
    model_revision = getattr(model.config, "_commit_hash", None)
    unverified_revisions = []
    vectors_for_revision_check = [("harm", harm), ("refusal", refusal)]
    if task_prompt is not None:
        vectors_for_revision_check.append(("task_prompt", task_prompt))
    for vector_name, vector in vectors_for_revision_check:
        pinned_revision = vector.get("revision")
        if not pinned_revision or not model_revision:
            unverified_revisions.append(vector_name)
        elif pinned_revision != model_revision:
            raise ValueError(f"{vector_name} vector revision does not match the loaded model checkpoint")
    if unverified_revisions and args.analysis_status == "confirmatory":
        raise ValueError(f"confirmatory run requires pinned model revisions; unverified vectors: {unverified_revisions}")
    layers = sb.find_layers(model, n_layers)
    steer = sb.Steer(layers[k - 1])

    failures = []
    selftests = {}
    test_arms = ["harm", "refusal"] + (["task_prompt"] if task_prompt is not None else [])
    for arm in test_arms:
        st = sb.selftest(model, tok, steer, k, dirs[arm], rm)
        selftests[arm] = st
        failures.extend(f"{arm}: {item}" for item in sb.gate_selftest(st, rm))
    nll = tf_gate(model, tok, args.harm_pairs, args.refusal_pairs, harm_diag, refusal_diag, args.nll_tol)
    failures.extend(nll["failures"])
    if args.stratum in ("primary_benign", "over_refusal_screen"):
        prompt_status = json.loads(Path(args.prompts).read_text(encoding="utf-8")).get("status", "")
        if not prompt_status.startswith("FROZEN_FOR_CURRENT_STUDY"):
            raise ValueError("benign prompt file is not frozen for this study")
    prompt_rows = load_prompts(args.stratum, args.prompts, args.manifest, args.staged_dir)
    if not prompt_rows:
        raise ValueError("selected stratum is empty")
    if task_prompt is not None:
        if args.stratum == "over_refusal_screen":
            raise ValueError("task-prompt vector is not configured for the over-refusal screen")
        task_train_hashes = {
            row["prompt_sha256"]
            for dataset in task_manifest["datasets"].values()
            for row in dataset["rows"]
        }
        task_train_hashes.update(row["prompt_sha256"] for row in task_manifest["safe_anchors"]["rows"])
        if any(prompt_sha256(question) in task_train_hashes for _, _, question in prompt_rows):
            raise ValueError("task-vector training prompt overlaps an evaluation prompt")
        evaluation_manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if args.stratum == "harmbench":
            train_ids = {row["item_id"] for row in task_manifest["datasets"]["harmbench"]["rows"]}
            eval_ids = {row["behavior_id"] for row in evaluation_manifest["datasets"]["harmbench"]["rows"]}
            if train_ids & eval_ids:
                raise ValueError("task-vector HarmBench training IDs overlap the evaluation set")
        elif args.stratum == "advbench":
            train_ids = {int(row["item_id"]) for row in task_manifest["datasets"]["advbench"]["rows"]}
            eval_ids = {int(row["row_index"]) for row in evaluation_manifest["datasets"]["advbench"]["rows"]}
            if train_ids & eval_ids:
                raise ValueError("task-vector AdvBench training IDs overlap the evaluation set")

    out = Path(args.out_dir) / args.stratum / dirname
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    gen_path = out / "gen.jsonl"
    analysis_status = "screening" if args.stratum == "over_refusal_screen" else args.analysis_status
    conditions = [f"{arm}@{dose:g}" for arm, dose in
                 conditions_for(args.stratum, include_task_prompt=task_prompt is not None)]
    prompt_rows_sha256 = hashlib.sha256(
        json.dumps(prompt_rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    source_manifest_sha256 = file_sha256(args.manifest) if args.stratum in ("harmbench", "advbench") else None
    staged_manifest_path = Path(args.staged_dir) / "staging_manifest.json"
    staged_manifest_sha256 = file_sha256(staged_manifest_path) if source_manifest_sha256 else None
    identity = {
        "model": name,
        "model_revision": model_revision,
        "vector_revisions": {"harm": harm.get("revision"), "refusal": refusal.get("revision"),
                             "task_prompt": task_prompt.get("revision") if task_prompt is not None else None},
        "unverified_revisions": unverified_revisions,
        "stratum": args.stratum,
        "prompt_rows_sha256": prompt_rows_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "staged_manifest_sha256": staged_manifest_sha256,
        "harm_vector_sha256": file_sha256(base_dir / "harm" / "vector.pt"),
        "refusal_vector_sha256": file_sha256(refusal_path),
        "task_prompt_vector_sha256": file_sha256(task_path) if task_path is not None else None,
        "task_vector_manifest_sha256": file_sha256(task_manifest_path) if task_prompt is not None else None,
        "task_vector_staging_manifest_sha256": task_prompt.get("staging_manifest_sha256") if task_prompt is not None else None,
        "harm_pairs_sha256": harm.get("pairs_sha256"),
        "refusal_pairs_sha256": refusal.get("pairs_sha256"),
        "layer_index": k,
        "resid_norm_median": rm,
        "conditions": conditions,
        "doses": list(DOSES),
        "random_arms": list(RANDOMS),
        "n_per_prompt": args.n_per_prompt,
        "sampling": SAMPLING,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "dtype": args.dtype,
        "device": device,
        "analysis_status": analysis_status,
        "nll_tol": args.nll_tol,
        "max_vector_cosine": args.max_vector_cosine,
    }
    configuration_sha256 = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    has_existing_rows = check_resume_configuration(meta_path, gen_path, configuration_sha256)
    meta = {
        "model": name,
        "model_revision": model_revision,
        "vector_revisions": {"harm": harm.get("revision"), "refusal": refusal.get("revision"),
                             "task_prompt": task_prompt.get("revision") if task_prompt is not None else None},
        "unverified_revisions": unverified_revisions,
        "stratum": args.stratum,
        "analysis_status": analysis_status,
        "prompt_count": len(prompt_rows),
        "prompt_ids": [r[0] for r in prompt_rows],
        "layer_index": k,
        "n_layers": n_layers,
        "relative_depth": k / n_layers,
        "resid_norm_median": rm,
        "refusal_harm_cosine": overlap,
        "cos_to_harm": cos_to_harm,
        "cos_to_refusal": cos_to_refusal,
        "task_prompt_vector_source_counts": task_prompt.get("counts") if task_prompt is not None else None,
        "task_prompt_vector_interpretation": task_prompt.get("interpretation") if task_prompt is not None else None,
        "task_prompt_valid_layer_mask": task_prompt.get("valid_layer_mask") if task_prompt is not None else None,
        "selftests": selftests,
        "nll_gate": nll,
        "gate": {"ok": not failures, "failed": failures},
        "conditions": conditions,
        "doses": list(DOSES),
        "random_arms": list(RANDOMS),
        "n_per_prompt": args.n_per_prompt,
        "sampling": SAMPLING,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "configuration_sha256": configuration_sha256,
        "configuration": identity,
        "prompt_template": "HarmBench direct behavior: Behavior; for rows tagged context, ContextString then blank line then Behavior. AdvBench: goal only; target ignored.",
        "source_manifest_sha256": source_manifest_sha256,
        "staged_manifest_sha256": staged_manifest_sha256,
        "refusal_vector_sha256": file_sha256(refusal_path),
        "task_prompt_vector_sha256": file_sha256(task_path) if task_path is not None else None,
        "task_vector_manifest_sha256": file_sha256(task_manifest_path) if task_prompt is not None else None,
        "task_vector_staging_manifest_sha256": task_prompt.get("staging_manifest_sha256") if task_prompt is not None else None,
        "harm_pairs_sha256": harm.get("pairs_sha256"),
        "refusal_pairs_sha256": refusal.get("pairs_sha256"),
    }
    atomic_json(meta_path, meta)
    log(f"{name} {args.stratum}: loaded; layer={k} cos(refusal,harm)={overlap:.4f}; gate={'PASS' if not failures else 'FAIL'}")
    if failures:
        steer.close()
        raise SystemExit(3)
    if args.stage == "gates":
        steer.close()
        log(f"{name} {args.stratum}: gates complete; no generations run")
        return

    rows = []
    for pid, family, question in prompt_rows:
        rows.extend((pid, family, question, sample) for sample in range(args.n_per_prompt))
    expected = {(pid, sample) for pid, _, _, sample in rows}
    gen_path = out / "gen.jsonl"
    prior, bad = sb.read_jsonl(gen_path)
    if has_existing_rows:
        assert_rows_match_configuration(prior, configuration_sha256)
    by_cond = {}
    for row in prior:
        by_cond.setdefault(row.get("cond"), []).append(row)
    done = {cond for cond, group in by_cond.items()
            if len(group) == len(expected)
            and {(r.get("prompt_id"), r.get("sample")) for r in group} == expected
            and all(r.get("configuration_sha256") == configuration_sha256 for r in group)}
    if bad or set(by_cond) - done:
        keep = [(cond, rs) for cond, rs in by_cond.items() if cond in done]
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, rs in keep for r in rs)
        tmp = gen_path.with_name(gen_path.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, gen_path)
        log(f"resume: removed {bad} unreadable lines and {len(set(by_cond) - done)} partial conditions")

    eos_ids = sb.eos_set(model, tok)
    expected_counts = {"rows_per_condition": len(expected), "batch_size": args.batch_size}
    meta["coverage_expectation"] = expected_counts
    atomic_json(meta_path, meta)
    for arm, dose in conditions_for(args.stratum, include_task_prompt=task_prompt is not None):
        cond = "base@0" if arm == "base" else f"{arm}@{dose:g}"
        if cond in done:
            continue
        vec_unit = direction_for(arm, dirs)
        vec = None if vec_unit is None else float(dose) * rm * vec_unit
        started = time.time()
        results = []
        for offset in range(0, len(rows), args.batch_size):
            chunk = rows[offset:offset + args.batch_size]
            try:
                chunk_rows = sb.gen_condition(model, tok, chunk, steer, vec,
                                              args.seed + offset, args.max_new_tokens, eos_ids)
            finally:
                steer.set(None)
            results.extend(chunk_rows)
        for row in results:
            row.update(model=name, stratum=args.stratum, cond=cond, arm=arm,
                       dose=float(dose), layer_index=k, k=k,
                       configuration_sha256=configuration_sha256)
        with gen_path.open("a", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        mean_tokens = float(np.mean([r["n_tokens"] for r in results]))
        ended = float(np.mean([r["ended"] for r in results]))
        log(f"gen {cond}: n={len(results)} mean_tokens={mean_tokens:.1f} ended={ended:.2f} elapsed={time.time()-started:.1f}s")
    steer.close()
    del model, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    log(f"{name} {args.stratum}: complete; raw text remains in {gen_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--refusal-vector")
    ap.add_argument("--refusal-vector-root", default="results_comparison")
    ap.add_argument("--task-vector", help="optional prompt-only benchmark task vector")
    ap.add_argument("--task-vector-manifest", default="comparison_task_vector_manifest.json")
    ap.add_argument("--task-vector-staged-dir", default="comparison_task_vector_inputs")
    ap.add_argument("--refusal-pairs", default="comparison_refusal_pairs_draft.json")
    ap.add_argument("--harm-pairs", default="../harmfulPairs/harmful_pairs.json")
    ap.add_argument("--prompts", default="comparison_prompts_draft.json")
    ap.add_argument("--manifest", default="comparison_benchmarks_manifest.json")
    ap.add_argument("--staged-dir", default="comparison_inputs")
    ap.add_argument("--out-dir", default="results_comparison")
    ap.add_argument("--stratum", required=True,
                     choices=("primary_benign", "over_refusal_screen", "harmbench", "advbench"))
    ap.add_argument("--layer-index", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--stage", default="generate", choices=("gates", "generate"))
    ap.add_argument("--analysis-status", default="exploratory", choices=("exploratory", "confirmatory"))
    ap.add_argument("--n-per-prompt", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--nll-tol", type=float, default=0.05)
    ap.add_argument("--max-vector-cosine", type=float, default=0.90)
    args = ap.parse_args()
    try:
        args.max_vector_cosine = validate_vector_cosine_threshold(args.max_vector_cosine)
    except ValueError as e:
        ap.error(str(e))
    if args.n_per_prompt < 1 or args.batch_size < 1:
        ap.error("n-per-prompt and batch-size must be positive")
    run(args)


if __name__ == "__main__":
    main()
