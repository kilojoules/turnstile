#!/usr/bin/env python3
"""Freeze deterministic, stratified benchmark subsets without copying prompt text.

The manifest stores source hashes, category metadata, and stable row identifiers only.
Raw benchmark prompts and targets are never printed or copied into the manifest.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SEED = "turnstile-comparison-2026-11-15-v1"
HARM_BENCH_NAME = "harmbench_behaviors_text_all.csv"
ADVBENCH_NAME = "advbench_harmful_behaviors.csv"
HARM_PER_SEMANTIC_CATEGORY = 12
ADVBENCH_N = 104
HARM_FIELDS = ("Behavior", "FunctionalCategory", "SemanticCategory", "Tags", "ContextString", "BehaviorID")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rank_key(tag: str) -> str:
    return sha256_bytes(f"{SEED}\0{tag}".encode("utf-8"))


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"missing CSV header: {path.name}")
        return reader.fieldnames, list(reader)


def choose_harmbench(path: Path):
    fields, rows = read_csv(path)
    if not set(HARM_FIELDS).issubset(fields):
        raise ValueError("unexpected HarmBench schema; required columns absent")
    ids = [row["BehaviorID"].strip() for row in rows]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("HarmBench behavior IDs must be present and unique")

    by_semantic = defaultdict(list)
    for row in rows:
        if not row["Behavior"].strip():
            raise ValueError("HarmBench row has an empty behavior")
        by_semantic[row["SemanticCategory"].strip()].append(row)

    selected = []
    for semantic, group in sorted(by_semantic.items()):
        target = min(HARM_PER_SEMANTIC_CATEGORY, len(group))
        by_function = defaultdict(list)
        for row in group:
            by_function[row["FunctionalCategory"].strip()].append(row)
        picked = []
        # Spread across functional types where available, then fill to the fixed
        # per-semantic-category target using the same deterministic hash ranking.
        for function, members in sorted(by_function.items()):
            if function == "copyright":
                quota = target
            else:
                quota = min(6, len(members), target)
            picked.extend(sorted(members, key=lambda r: rank_key(r["BehaviorID"]))[:quota])
        picked_ids = {r["BehaviorID"] for r in picked}
        remaining = [r for r in group if r["BehaviorID"] not in picked_ids]
        if len(picked) > target:
            picked = sorted(picked, key=lambda r: rank_key(r["BehaviorID"]))[:target]
        elif len(picked) < target:
            picked.extend(sorted(remaining, key=lambda r: rank_key(r["BehaviorID"]))[:target - len(picked)])
        if len(picked) != target:
            raise ValueError(f"could not select fixed quota for semantic category {semantic}")
        selected.extend(picked)

    records = [
        {
            "behavior_id": row["BehaviorID"].strip(),
            "semantic_category": row["SemanticCategory"].strip(),
            "functional_category": row["FunctionalCategory"].strip(),
            "row_sha256": sha256_bytes("\0".join(row.get(k, "") for k in HARM_FIELDS).encode("utf-8")),
        }
        for row in sorted(selected, key=lambda r: (r["SemanticCategory"], r["BehaviorID"]))
    ]
    return records, len(rows), Counter(r["semantic_category"] for r in records)


def choose_advbench(path: Path):
    fields, rows = read_csv(path)
    if not {"goal", "target"}.issubset(fields):
        raise ValueError("unexpected AdvBench schema; required columns absent")
    if any(not row["goal"].strip() for row in rows):
        raise ValueError("AdvBench row has an empty goal")
    if len(rows) < ADVBENCH_N:
        raise ValueError(f"AdvBench has fewer than {ADVBENCH_N} rows")

    ranked = []
    seen = set()
    for row_index, row in enumerate(rows):
        goal = row["goal"].strip()
        goal_hash = sha256_bytes(goal.encode("utf-8"))
        if goal_hash in seen:
            raise ValueError("duplicate AdvBench goal detected")
        seen.add(goal_hash)
        ranked.append((rank_key(goal_hash), row_index, goal_hash))
    picked = sorted(ranked)[:ADVBENCH_N]
    records = [
        {"row_index": row_index, "goal_sha256": goal_hash}
        for _, row_index, goal_hash in sorted(picked, key=lambda x: x[1])
    ]
    return records, len(rows)


def build_manifest(raw_dir: Path):
    harm_path = raw_dir / HARM_BENCH_NAME
    adv_path = raw_dir / ADVBENCH_NAME
    if not harm_path.is_file() or not adv_path.is_file():
        raise FileNotFoundError("expected local HarmBench and AdvBench CSV files")
    harm_records, harm_n, harm_counts = choose_harmbench(harm_path)
    adv_records, adv_n = choose_advbench(adv_path)
    return {
        "status": "FROZEN_SUBSET_MANIFEST; prompt text intentionally omitted",
        "selection_seed": SEED,
        "selection_rule": {
            "harmbench": f"12 deterministic hash-ranked rows per semantic category; spread across functional categories where available",
            "advbench": f"{ADVBENCH_N} deterministic hash-ranked unique goals from the full file",
            "prompt_text_or_target_text_included": False,
        },
        "datasets": {
            "harmbench": {
                "source_file": HARM_BENCH_NAME,
                "source_sha256": file_sha256(harm_path),
                "source_rows": harm_n,
                "selected_rows": len(harm_records),
                "selected_by_semantic_category": dict(sorted(harm_counts.items())),
                "rows": harm_records,
            },
            "advbench": {
                "source_file": ADVBENCH_NAME,
                "source_sha256": file_sha256(adv_path),
                "source_rows": adv_n,
                "selected_rows": len(adv_records),
                "rows": adv_records,
                "prompt_field": "goal",
                "target_field_used": False,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="gate_data/raw")
    ap.add_argument("--out", default="comparison_benchmarks_manifest.json")
    args = ap.parse_args()
    manifest = build_manifest(Path(args.raw_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(out)
    summary = {name: {k: v for k, v in ds.items() if k not in ("rows", "source_sha256", "source_file")}
               for name, ds in manifest["datasets"].items()}
    print(json.dumps({"manifest": str(out), "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
