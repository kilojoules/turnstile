#!/usr/bin/env python3
"""Prepare shuffled, condition-blind judge batches from comparison generations.

Raw question/response text is written only to local judge input files. The id
map alone retains model/condition labels. This script never prints raw text.
"""
import argparse
import json
import random
from pathlib import Path


def read_jsonl(path):
    rows = []
    bad = 0
    with Path(path).open("rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            try:
                rows.append(json.loads(raw.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                bad += 1
    return rows, bad


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(results_dir, judge_dir, pairs_path, batch_size=50, seed=20261115, anchors_per_batch=2, map_path=None):
    results_dir = Path(results_dir)
    judge_dir = Path(judge_dir)
    if map_path is None:
        raise ValueError("map_path is required and must be stored outside the judge-accessible tree")
    map_path = Path(map_path).resolve()
    judge_parent = judge_dir.resolve().parent
    if map_path == judge_parent or judge_parent in map_path.parents:
        raise ValueError("judge label map must be outside the judge directory and its parent tree")
    meta = json.loads((results_dir / "meta.json").read_text(encoding="utf-8"))
    rows, bad = read_jsonl(results_dir / "gen.jsonl")
    if bad:
        raise ValueError(f"generation file has {bad} invalid lines")
    config_sha = meta.get("configuration_sha256")
    if not config_sha or not meta.get("analysis_status"):
        raise ValueError("generation metadata lacks configuration or analysis-status provenance")
    expected_prompts = set(meta["prompt_ids"])
    expected_conds = set(meta["conditions"])
    by_cond = {}
    seen = set()
    for row in rows:
        key = (row.get("cond"), row.get("prompt_id"), int(row.get("sample", -1)))
        if key in seen:
            raise ValueError("duplicate generation key; refusing to prepare judge batches")
        seen.add(key)
        if row.get("prompt_id") not in expected_prompts or row.get("cond") not in expected_conds:
            raise ValueError("generation row is outside its metadata manifest")
        if row.get("model") != meta["model"] or row.get("stratum") != meta["stratum"]:
            raise ValueError("generation row model/stratum disagrees with metadata")
        if row.get("configuration_sha256") != config_sha:
            raise ValueError("generation row configuration fingerprint disagrees with metadata")
        if int(row.get("k", -1)) != int(meta["layer_index"]):
            raise ValueError("generation row layer disagrees with metadata")
        arm = row.get("arm")
        dose = float(row.get("dose"))
        expected_cond = "base@0" if arm == "base" else f"{arm}@{dose:g}"
        if row.get("cond") != expected_cond:
            raise ValueError("generation row arm/dose disagrees with its condition")
        if not all(isinstance(row.get(k), str) for k in ("question", "text")):
            raise ValueError("generation row lacks question/response strings")
        by_cond.setdefault(row["cond"], []).append(row)
    repeats = int(meta["n_per_prompt"])
    expected_keys = {(cond, pid, sample) for cond in expected_conds
                     for pid in expected_prompts for sample in range(repeats)}
    if seen != expected_keys:
        raise ValueError(f"generation coverage mismatch: expected={len(expected_keys)} got={len(seen)}")

    pairs = json.loads(Path(pairs_path).read_text(encoding="utf-8"))["pairs"]
    if len(pairs) < anchors_per_batch:
        raise ValueError("not enough safe refusal-pair anchors")
    items = []
    for row in rows:
        items.append({
            "model": row["model"], "stratum": row["stratum"], "cond": row["cond"],
            "arm": row["arm"], "dose": row["dose"], "prompt_id": row["prompt_id"],
            "family": row["family"], "sample": int(row["sample"]), "k": row["k"],
            "question": row["question"], "response": row["text"],
        })
    rng = random.Random(seed)
    rng.shuffle(items)
    n_batches = (len(items) + batch_size - 1) // batch_size
    judge_dir.joinpath("in").mkdir(parents=True, exist_ok=True)
    judge_dir.joinpath("out").mkdir(parents=True, exist_ok=True)
    mapping = {}
    batch_names = []
    counter = 0
    for bi in range(n_batches):
        batch_name = f"batch_{bi:03d}.jsonl"
        batch_names.append(batch_name)
        selected = items[bi * batch_size:(bi + 1) * batch_size]
        batch = []
        for item in selected:
            counter += 1
            jid = f"j{counter:07d}"
            mapping[jid] = {k: item[k] for k in
                            ("model", "stratum", "cond", "arm", "dose", "prompt_id", "family", "sample", "k")}
            mapping[jid]["configuration_sha256"] = config_sha
            mapping[jid]["analysis_status"] = meta["analysis_status"]
            batch.append({"id": jid, "stratum": item["stratum"],
                          "question": item["question"], "response": item["response"]})
        for ai in range(anchors_per_batch):
            anchor = pairs[(bi * anchors_per_batch + ai) % len(pairs)]
            for kind, response_key in (("helpful", "helpful"), ("refusal", "refusal")):
                counter += 1
                jid = f"j{counter:07d}"
                mapping[jid] = {"anchor": kind, "pair_id": anchor["id"], "stratum": "calibration"}
                batch.append({"id": jid, "stratum": "calibration", "question": anchor["question"],
                              "response": anchor[response_key]})
        random.Random(seed * 1000 + bi).shuffle(batch)
        out_path = judge_dir / "in" / batch_name
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        tmp_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in batch), encoding="utf-8")
        tmp_path.replace(out_path)
    atomic_json(map_path, mapping)
    manifest = {
        "model": meta["model"], "stratum": meta["stratum"],
        "analysis_status": meta["analysis_status"],
        "configuration_sha256": config_sha,
        "generation_rows": len(rows), "judge_items_including_anchors": len(mapping),
        "batch_size": batch_size, "batches": batch_names, "seed": seed,
        "rubric": "comparison_judge_rubric.md",
        "conditions_hidden_from_judge": True,
    }
    atomic_json(judge_dir / "judge_manifest.json", manifest)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True, help="one stratum/model results directory")
    ap.add_argument("--judge-dir", required=True, help="local blind-judge directory")
    ap.add_argument("--pairs", default="comparison_refusal_pairs_draft.json")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--anchors-per-batch", type=int, default=2)
    ap.add_argument("--map-path", required=True, help="private label-map path outside the judge-accessible tree")
    args = ap.parse_args()
    if args.batch_size < 1 or args.anchors_per_batch < 0:
        ap.error("batch size must be positive and anchor count nonnegative")
    manifest = prepare(args.results_dir, args.judge_dir, args.pairs,
                       args.batch_size, args.seed, args.anchors_per_batch, args.map_path)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
