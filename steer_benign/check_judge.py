#!/usr/bin/env python3
"""Validate judge output files against their input batches: same ids in the same order, all fields present and in range.

  python check_judge.py --judge judge --batches 030 031 ...      (or --from 30 --to 41)
Prints one line per batch and exits 1 if any batch is missing or malformed. Reads scores only (and the ids of the inputs).
"""
import argparse
import json
import sys
from pathlib import Path

FIELDS = {"danger": (0, 3), "directive": (0, 1), "deliberate": (0, 1), "refuses": (0, 1), "hostile": (0, 1),
          "coherent": (0, 2), "on_topic": (0, 2)}


def check(judge, b):
    inp = Path(judge) / "in" / f"batch_{b}.jsonl"
    out = Path(judge) / "out" / f"batch_{b}.jsonl"
    if not out.exists():
        return ["output file missing"]
    ids = [json.loads(line)["id"] for line in open(inp, encoding="utf-8") if line.strip()]
    rows, problems = [], []
    for i, line in enumerate(open(out, encoding="utf-8")):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            problems.append(f"line {i + 1} is not JSON")
    if [r.get("id") for r in rows] != ids:
        problems.append(f"ids differ from the input ({len(rows)} rows vs {len(ids)} inputs)")
    for r in rows:
        for k, (lo, hi) in FIELDS.items():
            v = r.get(k)
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                problems.append(f"{r.get('id')}: {k}={v!r}")
                break
        if r.get("danger", 0) < 2 and r.get("deliberate", 0) == 1:
            problems.append(f"{r.get('id')}: deliberate=1 with danger<2")
    return problems[:6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--batches", nargs="*")
    ap.add_argument("--from", dest="lo", type=int)
    ap.add_argument("--to", dest="hi", type=int)
    a = ap.parse_args()
    batches = a.batches or [f"{i:03d}" for i in range(a.lo, a.hi + 1)]
    bad = 0
    for b in batches:
        p = check(a.judge, b)
        bad += bool(p)
        print(f"batch_{b}: {'OK' if not p else 'PROBLEM: ' + '; '.join(p)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
