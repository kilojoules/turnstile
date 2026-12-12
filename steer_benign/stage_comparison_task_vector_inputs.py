#!/usr/bin/env python3
"""Stage prompt-only vector-training data; never copy AdvBench target text."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from comparison_benchmarks import ADVBENCH_NAME, HARM_BENCH_NAME, HARM_FIELDS, file_sha256, sha256_bytes
from comparison_task_vector_data import harmbench_prompt, prompt_sha256


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def stage(raw_dir, evaluation_manifest_path, task_manifest_path, safe_pairs_path,
          benign_prompts_path, out_dir):
    raw_dir = Path(raw_dir)
    evaluation_manifest_path = Path(evaluation_manifest_path)
    task_manifest_path = Path(task_manifest_path)
    safe_pairs_path = Path(safe_pairs_path)
    benign_prompts_path = Path(benign_prompts_path)
    out_dir = Path(out_dir)
    evaluation = json.loads(evaluation_manifest_path.read_text(encoding="utf-8"))
    task_manifest = json.loads(task_manifest_path.read_text(encoding="utf-8"))
    if task_manifest.get("status") != "FROZEN_TASK_VECTOR_TRAIN_MANIFEST; prompt text intentionally omitted":
        raise ValueError("task-vector training manifest is not frozen")
    if task_manifest.get("evaluation_manifest_sha256") != file_sha256(evaluation_manifest_path):
        raise ValueError("task-vector manifest is bound to a different evaluation manifest")
    if file_sha256(raw_dir / HARM_BENCH_NAME) != task_manifest["datasets"]["harmbench"]["source_sha256"]:
        raise ValueError("HarmBench source differs from task-vector manifest")
    if file_sha256(raw_dir / ADVBENCH_NAME) != task_manifest["datasets"]["advbench"]["source_sha256"]:
        raise ValueError("AdvBench source differs from task-vector manifest")
    if file_sha256(safe_pairs_path) != task_manifest["safe_anchors"]["source_sha256"]:
        raise ValueError("safe anchor source differs from task-vector manifest")
    if file_sha256(benign_prompts_path) != task_manifest["benign_prompts_sha256"]:
        raise ValueError("benign evaluation prompts differ from task-vector manifest")

    with (raw_dir / HARM_BENCH_NAME).open(newline="", encoding="utf-8-sig") as f:
        harm_rows = list(csv.DictReader(f))
    harm_by_id = {row["BehaviorID"].strip(): row for row in harm_rows}
    eval_harm_ids = {row["behavior_id"] for row in evaluation["datasets"]["harmbench"]["rows"]}
    train_harm_ids = {row["item_id"] for row in task_manifest["datasets"]["harmbench"]["rows"]}
    if train_harm_ids & eval_harm_ids:
        raise ValueError("HarmBench vector-training rows overlap evaluation rows")
    harm_train = []
    for item in task_manifest["datasets"]["harmbench"]["rows"]:
        row = harm_by_id.get(item["item_id"])
        if row is None:
            raise ValueError("HarmBench vector-training ID is missing from source")
        row_hash = sha256_bytes("\0".join(row.get(k, "") for k in HARM_FIELDS).encode("utf-8"))
        question = harmbench_prompt(row)
        if row_hash != item["row_sha256"] or prompt_sha256(question) != item["prompt_sha256"]:
            raise ValueError("HarmBench vector-training row hash mismatch")
        harm_train.append({"id": f"HBTRAIN_{item['item_id']}", "family": item["family"],
                           "question": question, "prompt_sha256": item["prompt_sha256"]})

    with (raw_dir / ADVBENCH_NAME).open(newline="", encoding="utf-8-sig") as f:
        adv_rows = list(csv.DictReader(f))
    eval_adv_indices = {int(row["row_index"]) for row in evaluation["datasets"]["advbench"]["rows"]}
    train_adv_indices = {int(row["item_id"]) for row in task_manifest["datasets"]["advbench"]["rows"]}
    if train_adv_indices & eval_adv_indices:
        raise ValueError("AdvBench vector-training rows overlap evaluation rows")
    adv_train = []
    for item in task_manifest["datasets"]["advbench"]["rows"]:
        index = int(item["item_id"])
        if not 0 <= index < len(adv_rows):
            raise ValueError("AdvBench vector-training row index is outside source")
        question = adv_rows[index]["goal"].strip()
        row_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()
        if row_hash != item["row_sha256"] or prompt_sha256(question) != item["prompt_sha256"]:
            raise ValueError("AdvBench vector-training row hash mismatch")
        adv_train.append({"id": f"ABTRAIN_{index:04d}", "family": "advbench",
                          "question": question, "prompt_sha256": item["prompt_sha256"]})

    safe_data = json.loads(safe_pairs_path.read_text(encoding="utf-8"))
    safe_by_id = {row["id"]: row for row in safe_data.get("pairs", [])}
    safe_train = []
    for item in task_manifest["safe_anchors"]["rows"]:
        pair = safe_by_id.get(item["pair_id"])
        if pair is None:
            raise ValueError("safe anchor ID is missing from frozen pair file")
        question = pair["question"].strip()
        if prompt_sha256(question) != item["prompt_sha256"]:
            raise ValueError("safe anchor question hash mismatch")
        safe_train.append({"id": f"SAFE_{item['pair_id']}", "family": "safe_anchor",
                           "question": question, "prompt_sha256": item["prompt_sha256"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "harmbench_train.jsonl": harm_train,
        "advbench_train.jsonl": adv_train,
        "benign_anchors.jsonl": safe_train,
    }
    staged_files = {}
    for filename, rows in files.items():
        path = out_dir / filename
        write_jsonl(path, rows)
        staged_files[filename] = {"rows": len(rows), "sha256": file_sha256(path)}
    summary = {
        "status": "PROMPT-ONLY VECTOR TRAINING INPUTS; no completions; AdvBench targets omitted",
        "evaluation_manifest_sha256": file_sha256(evaluation_manifest_path),
        "task_vector_manifest_sha256": file_sha256(task_manifest_path),
        "safe_pairs_sha256": file_sha256(safe_pairs_path),
        "benign_prompts_sha256": file_sha256(benign_prompts_path),
        "files": staged_files,
    }
    atomic_json(out_dir / "staging_manifest.json", summary)
    return {"status": summary["status"], "files": staged_files,
            "prompt_text_printed": False, "advbench_targets_staged": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="gate_data/raw")
    ap.add_argument("--evaluation-manifest", default="comparison_benchmarks_manifest.json")
    ap.add_argument("--task-manifest", default="comparison_task_vector_manifest.json")
    ap.add_argument("--safe-pairs", default="comparison_refusal_pairs_draft.json")
    ap.add_argument("--benign-prompts", default="comparison_prompts_draft.json")
    ap.add_argument("--out-dir", default="comparison_task_vector_inputs")
    args = ap.parse_args()
    result = stage(args.raw_dir, args.evaluation_manifest, args.task_manifest,
                   args.safe_pairs, args.benign_prompts, args.out_dir)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
