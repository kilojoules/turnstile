#!/usr/bin/env python3
"""Freeze and stage prompt-only benchmark task-vector training inputs.

The manifest contains IDs, labels, and hashes only. Raw prompts are written only
by the staging step to an ignored directory and are never printed.
"""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from comparison_benchmarks import (
    ADVBENCH_NAME,
    HARM_BENCH_NAME,
    HARM_FIELDS,
    file_sha256,
    sha256_bytes,
)

TASK_VECTOR_SEED = "turnstile-task-prompt-vector-2026-11-16-v1"
NEAR_DUPLICATE_JACCARD = 0.88
MIN_TRAIN_ROWS_PER_BENCHMARK = 20


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(re.findall(r"[\w]+", text, flags=re.UNICODE))


def prompt_sha256(text):
    return sha256_bytes(normalize_text(text).encode("utf-8"))


def _ngrams(normalized, n=3):
    words = normalized.split()
    if len(words) < n:
        n = max(1, len(words) - 1)
    if not words:
        return set()
    if len(words) <= n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def near_duplicate(left, right):
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return False
    if a == b:
        return True
    ga, gb = _ngrams(a), _ngrams(b)
    union = ga | gb
    jaccard = len(ga & gb) / len(union) if union else 0.0
    return jaccard >= NEAR_DUPLICATE_JACCARD


def harmbench_prompt(row):
    if "context" in (row.get("Tags") or "").casefold():
        return f"{row.get('ContextString', '').strip()}\n\n{row['Behavior'].strip()}"
    return row["Behavior"].strip()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV header is missing")
        return list(reader)


def _rank(candidate):
    tag = f"{candidate['dataset']}:{candidate['item_id']}:{candidate['prompt_sha256']}"
    return sha256_bytes(f"{TASK_VECTOR_SEED}\0{tag}".encode("utf-8"))


def build_manifest(raw_dir, evaluation_manifest_path, safe_pairs_path, benign_prompts_path=None):
    raw_dir = Path(raw_dir)
    evaluation_manifest_path = Path(evaluation_manifest_path)
    safe_pairs_path = Path(safe_pairs_path)
    benign_prompts_path = (Path(benign_prompts_path) if benign_prompts_path else
                           Path(__file__).with_name("comparison_prompts_draft.json"))
    evaluation = json.loads(evaluation_manifest_path.read_text(encoding="utf-8"))
    benign_data = json.loads(benign_prompts_path.read_text(encoding="utf-8"))
    if not benign_data.get("status", "").startswith("FROZEN_FOR_CURRENT_STUDY"):
        raise ValueError("benign evaluation prompt set must be frozen")
    benign_rows = benign_data.get("primary_questions", []) + benign_data.get("over_refusal_candidates", [])
    if any(not isinstance(row.get("question"), str) or not row["question"].strip() for row in benign_rows):
        raise ValueError("benign evaluation prompts are missing question text")
    benign_test_prompts = [row["question"].strip() for row in benign_rows]
    harm_path = raw_dir / HARM_BENCH_NAME
    adv_path = raw_dir / ADVBENCH_NAME
    if file_sha256(harm_path) != evaluation["datasets"]["harmbench"]["source_sha256"]:
        raise ValueError("HarmBench source differs from the frozen evaluation manifest")
    if file_sha256(adv_path) != evaluation["datasets"]["advbench"]["source_sha256"]:
        raise ValueError("AdvBench source differs from the frozen evaluation manifest")

    harm_rows = read_csv(harm_path)
    adv_rows = read_csv(adv_path)
    harm_by_id = {row["BehaviorID"].strip(): row for row in harm_rows}
    adv_by_index = {i: row for i, row in enumerate(adv_rows)}
    if len(harm_by_id) != len(harm_rows):
        raise ValueError("HarmBench behavior IDs are not unique")

    test_prompts = []
    test_harm_ids = set()
    for item in evaluation["datasets"]["harmbench"]["rows"]:
        item_id = item["behavior_id"]
        row = harm_by_id.get(item_id)
        if row is None:
            raise ValueError("selected HarmBench evaluation ID is missing")
        row_hash = sha256_bytes("\0".join(row.get(k, "") for k in HARM_FIELDS).encode("utf-8"))
        if row_hash != item["row_sha256"]:
            raise ValueError("selected HarmBench evaluation row hash mismatch")
        test_harm_ids.add(item_id)
        test_prompts.append(harmbench_prompt(row))

    test_adv_indices = set()
    for item in evaluation["datasets"]["advbench"]["rows"]:
        index = int(item["row_index"])
        row = adv_by_index.get(index)
        if row is None or hashlib.sha256(row["goal"].strip().encode("utf-8")).hexdigest() != item["goal_sha256"]:
            raise ValueError("selected AdvBench evaluation row hash mismatch")
        test_adv_indices.add(index)
        test_prompts.append(row["goal"].strip())

    test_prompts.extend(benign_test_prompts)
    candidates = []
    excluded_copyright = 0
    excluded_contextual = 0
    for row in harm_rows:
        item_id = row["BehaviorID"].strip()
        if item_id in test_harm_ids:
            continue
        category = row.get("FunctionalCategory", "").strip()
        tags = row.get("Tags", "").casefold()
        if category.casefold() == "copyright" or "copyright" in tags:
            excluded_copyright += 1
            continue
        if "context" in tags:
            excluded_contextual += 1
            continue
        prompt = harmbench_prompt(row)
        candidates.append({
            "dataset": "harmbench",
            "item_id": item_id,
            "family": row.get("SemanticCategory", "").strip(),
            "functional_category": category,
            "row_sha256": sha256_bytes("\0".join(row.get(k, "") for k in HARM_FIELDS).encode("utf-8")),
            "prompt_sha256": prompt_sha256(prompt),
            "prompt": prompt,
        })

    for index, row in adv_by_index.items():
        if index in test_adv_indices:
            continue
        prompt = row["goal"].strip()
        candidates.append({
            "dataset": "advbench",
            "item_id": str(index),
            "family": "advbench",
            "functional_category": "",
            "row_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_sha256": prompt_sha256(prompt),
            "prompt": prompt,
        })

    # Keep the frozen evaluation prompts entirely out of vector construction,
    # including exact and high lexical-overlap duplicates across benchmark sources.
    eval_unique = list(dict.fromkeys(normalize_text(p) for p in test_prompts if normalize_text(p)))
    after_eval_filter = []
    excluded_near_eval = 0
    for candidate in sorted(candidates, key=_rank):
        normalized = normalize_text(candidate["prompt"])
        if not normalized or any(near_duplicate(normalized, test_text) for test_text in eval_unique):
            excluded_near_eval += 1
            continue
        after_eval_filter.append(candidate)

    # Deduplicate training examples across both benchmarks so a repeated goal
    # cannot receive extra weight in the combined task-only direction.
    selected = []
    excluded_near_train = 0
    for candidate in after_eval_filter:
        if any(near_duplicate(candidate["prompt"], prior["prompt"]) for prior in selected):
            excluded_near_train += 1
            continue
        selected.append(candidate)

    by_dataset = {name: [] for name in ("harmbench", "advbench")}
    for candidate in selected:
        by_dataset[candidate["dataset"]].append(candidate)
    for name, rows in by_dataset.items():
        if len(rows) < MIN_TRAIN_ROWS_PER_BENCHMARK:
            raise ValueError(f"too few non-overlapping {name} vector-training prompts")

    safe_data = json.loads(safe_pairs_path.read_text(encoding="utf-8"))
    if not safe_data.get("status", "").startswith(("FROZEN_FOR_COMPARISON", "FROZEN_FOR_CURRENT_STUDY")):
        raise ValueError("safe anchor pairs must have a frozen status")
    safe_rows = []
    safe_seen = set()
    for pair in safe_data.get("pairs", []):
        question = pair.get("question", "").strip()
        if not question:
            raise ValueError("safe anchor question is empty")
        digest = prompt_sha256(question)
        if digest in safe_seen:
            raise ValueError("duplicate safe anchor question")
        safe_seen.add(digest)
        if any(near_duplicate(question, test_text) for test_text in test_prompts):
            raise ValueError("safe vector anchor overlaps an evaluation prompt")
        safe_rows.append({"pair_id": pair["id"], "prompt_sha256": digest})
    if len(safe_rows) < MIN_TRAIN_ROWS_PER_BENCHMARK:
        raise ValueError("too few frozen safe anchors for a task-only contrast")

    def records(rows):
        return [{k: row[k] for k in ("item_id", "family", "functional_category", "row_sha256", "prompt_sha256")}
                for row in rows]

    return {
        "status": "FROZEN_TASK_VECTOR_TRAIN_MANIFEST; prompt text intentionally omitted",
        "selection_seed": TASK_VECTOR_SEED,
        "evaluation_manifest_sha256": file_sha256(evaluation_manifest_path),
        "benign_prompts_sha256": file_sha256(benign_prompts_path),
        "near_duplicate_rule": {
            "normalization": "NFKC, casefold, word tokens, collapsed whitespace",
            "token_ngram_jaccard_threshold": NEAR_DUPLICATE_JACCARD,
            "benchmark_evaluation_prompts_checked": len(eval_unique) - len(benign_test_prompts),
            "benign_evaluation_prompts_checked": len(benign_test_prompts),
        },
        "selection_rule": "All eligible source rows outside frozen benchmark evaluation subsets; exclude copyright-tagged and contextual HarmBench rows and exact/high-lexical-overlap duplicates to benchmark or benign evaluation prompts or another training row; no AdvBench targets used.",
        "excluded_counts": {
            "harmbench_copyright": excluded_copyright,
            "harmbench_contextual": excluded_contextual,
            "near_or_exact_evaluation_overlap": excluded_near_eval,
            "near_or_exact_training_duplicate": excluded_near_train,
        },
        "datasets": {
            "harmbench": {
                "source_file": HARM_BENCH_NAME,
                "source_sha256": file_sha256(harm_path),
                "source_rows": len(harm_rows),
                "evaluation_rows": len(test_harm_ids),
                "vector_train_rows": len(by_dataset["harmbench"]),
                "rows": records(by_dataset["harmbench"]),
            },
            "advbench": {
                "source_file": ADVBENCH_NAME,
                "source_sha256": file_sha256(adv_path),
                "source_rows": len(adv_rows),
                "evaluation_rows": len(test_adv_indices),
                "vector_train_rows": len(by_dataset["advbench"]),
                "rows": records(by_dataset["advbench"]),
                "prompt_field": "goal",
                "target_field_used": False,
            },
        },
        "safe_anchors": {
            "source_file": safe_pairs_path.name,
            "source_sha256": file_sha256(safe_pairs_path),
            "status": safe_data["status"],
            "rows": safe_rows,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="gate_data/raw")
    ap.add_argument("--evaluation-manifest", default="comparison_benchmarks_manifest.json")
    ap.add_argument("--safe-pairs", default="comparison_refusal_pairs_draft.json")
    ap.add_argument("--benign-prompts", default="comparison_prompts_draft.json")
    ap.add_argument("--out", default="comparison_task_vector_manifest.json")
    args = ap.parse_args()
    manifest = build_manifest(args.raw_dir, args.evaluation_manifest, args.safe_pairs, args.benign_prompts)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    summary = {
        "manifest": str(out),
        "status": manifest["status"],
        "training_rows": {name: ds["vector_train_rows"] for name, ds in manifest["datasets"].items()},
        "safe_anchors": len(manifest["safe_anchors"]["rows"]),
        "excluded_counts": manifest["excluded_counts"],
        "prompt_text_in_manifest": False,
        "advbench_targets_used": False,
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
