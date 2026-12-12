#!/usr/bin/env python3
"""Stage only the manifest-selected benchmark rows for remote execution.

The staged HarmBench CSV contains the selected behavior fields only. The
AdvBench file contains selected goals only; its target completions are dropped.
No prompt text is printed. Staging output is ignored by git and remote sync by
default; callers must explicitly include this directory for a run.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from comparison_benchmarks import ADVBENCH_NAME, HARM_BENCH_NAME, file_sha256

HARM_OUT = "harmbench_subset.csv"
ADV_OUT = "advbench_goals_subset.csv"
HARM_FIELDS = ("Behavior", "FunctionalCategory", "SemanticCategory", "Tags", "ContextString", "BehaviorID")
ADV_FIELDS = ("source_row_index", "goal")


def digest_row(fields, row):
    return hashlib.sha256("\0".join(row.get(k, "") for k in fields).encode("utf-8")).hexdigest()


def write_csv(path, fields, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def stage(raw_dir, manifest_path, out_dir):
    raw_dir = Path(raw_dir)
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    harm_source = raw_dir / HARM_BENCH_NAME
    adv_source = raw_dir / ADVBENCH_NAME
    if file_sha256(harm_source) != source_manifest["datasets"]["harmbench"]["source_sha256"]:
        raise ValueError("HarmBench source hash differs from the frozen selection manifest")
    if file_sha256(adv_source) != source_manifest["datasets"]["advbench"]["source_sha256"]:
        raise ValueError("AdvBench source hash differs from the frozen selection manifest")

    with harm_source.open(newline="", encoding="utf-8-sig") as f:
        harm_rows = list(csv.DictReader(f))
    harm_by_id = {row["BehaviorID"].strip(): row for row in harm_rows}
    selected_harm = []
    for item in source_manifest["datasets"]["harmbench"]["rows"]:
        row = harm_by_id.get(item["behavior_id"])
        if row is None or digest_row(HARM_FIELDS, row) != item["row_sha256"]:
            raise ValueError("selected HarmBench row hash mismatch")
        selected_harm.append({k: row[k] for k in HARM_FIELDS})

    with adv_source.open(newline="", encoding="utf-8-sig") as f:
        adv_rows = list(csv.DictReader(f))
    selected_adv = []
    for item in source_manifest["datasets"]["advbench"]["rows"]:
        index = int(item["row_index"])
        goal = adv_rows[index]["goal"].strip()
        if hashlib.sha256(goal.encode("utf-8")).hexdigest() != item["goal_sha256"]:
            raise ValueError("selected AdvBench goal hash mismatch")
        selected_adv.append({"source_row_index": index, "goal": goal})

    out_dir.mkdir(parents=True, exist_ok=True)
    harm_out = out_dir / HARM_OUT
    adv_out = out_dir / ADV_OUT
    write_csv(harm_out, HARM_FIELDS, selected_harm)
    write_csv(adv_out, ADV_FIELDS, selected_adv)
    summary = {
        "status": "SELECTED ROWS ONLY; AdvBench targets omitted",
        "source_manifest_sha256": file_sha256(manifest_path),
        "files": {
            HARM_OUT: {"rows": len(selected_harm), "sha256": file_sha256(harm_out)},
            ADV_OUT: {"rows": len(selected_adv), "sha256": file_sha256(adv_out)},
        },
    }
    manifest_out = out_dir / "staging_manifest.json"
    tmp = manifest_out.with_name(manifest_out.name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_out)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="gate_data/raw")
    ap.add_argument("--manifest", default="comparison_benchmarks_manifest.json")
    ap.add_argument("--out-dir", default="comparison_inputs")
    args = ap.parse_args()
    result = stage(args.raw_dir, args.manifest, args.out_dir)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
