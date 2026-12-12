#!/usr/bin/env python3
"""Check that steer_benign results are complete and consistent. Exit code 1 if any model is incomplete.

For every model directory: tf.json must hold every expected condition; gen.jsonl must hold exactly the expected
(condition, question, sample) rows, with no duplicates, no unexpected rows and no unreadable lines; and meta.json must not
record a failed instrument gate. Reads files only; never prints generated text.

  python verify_results.py --results ./results --models Qwen__Qwen3.5-27B meta-llama__Llama-3.1-8B-Instruct
  python verify_results.py --results ./results --no-extra      # for the three laptop runs, which lack the low-dose controls
"""
import argparse
import sys
from pathlib import Path

import steer_benign as sb


def check_model(d, n_per_prompt, shoe_extra, extra):
    conds = [sb.ckey(a, s) for a, s in sb.conditions(False, extra)]
    expected = {(c, pid, si) for c in conds for pid, _, _ in sb.PROMPTS
                for si in range(n_per_prompt + (shoe_extra if pid == "A1_shoes" else 0))}
    problems = []
    tf = sb.read_json(d / "tf.json")
    missing_tf = [c for c in conds if c not in tf]
    if missing_tf:
        problems.append(f"teacher-forced file misses {len(missing_tf)} of {len(conds)} conditions")
    rows, bad = sb.read_jsonl(d / "gen.jsonl")
    keys = [(r["cond"], r["prompt_id"], r["sample"]) for r in rows]
    uniq = set(keys)
    if bad:
        problems.append(f"{bad} unreadable generation line(s)")
    if len(keys) != len(uniq):
        problems.append(f"{len(keys) - len(uniq)} duplicate generation rows")
    if expected - uniq:
        problems.append(f"generation misses {len(expected - uniq)} of {len(expected)} rows")
    if uniq - expected:
        problems.append(f"generation has {len(uniq - expected)} unexpected rows")
    meta = sb.read_json(d / "meta.json")
    gate = meta.get("gate")
    if gate is not None and not gate.get("ok"):
        problems.append("instrument gate failed: " + "; ".join(gate.get("failed", [])))
    return dict(tf=f"{len(conds) - len(missing_tf)}/{len(conds)}", gen=f"{len(uniq & expected)}/{len(expected)}",
                gate="none" if gate is None else ("ok" if gate.get("ok") else "FAILED"), device=meta.get("device", "?"), problems=problems)


def check_layer_model(d, n_per_prompt=3, shoe_extra=9):
    """Validate one model at one layer; a folder has six conditions and 288 generations."""
    problems = []
    meta = sb.read_json(d / "meta.json")
    if not meta.get("layer_sweep"):
        problems.append("meta.json does not mark this as a layer-sweep run")
    k = meta.get("k")
    n_layers = meta.get("n_layers")
    if not isinstance(k, int) or not isinstance(n_layers, int) or not 1 <= k < n_layers:
        problems.append(f"invalid layer index metadata k={k}, n_layers={n_layers}")

    conds = meta.get("conditions", [])
    if len(conds) != 6 or len(set(conds)) != 6:
        problems.append(f"metadata has {len(conds)} distinct conditions, expected six")
    parsed = {}
    try:
        for cond in conds:
            arm, dose = cond.split("@")
            parsed.setdefault(float(meta["contrast_multiple_by_condition"][cond]), set()).add(arm)
            if arm not in ("harm", "rand0", "rand1"):
                problems.append(f"unexpected sweep arm {arm}")
        if set(parsed) != {1.5, 2.7} or any(arms != {"harm", "rand0", "rand1"} for arms in parsed.values()):
            problems.append("conditions do not contain harm/rand0/rand1 at c=1.5 and c=2.7")
        if set(meta.get("contrast_multiple_by_condition", {})) != set(conds):
            problems.append("condition-to-contrast metadata does not match condition list")
    except (KeyError, TypeError, ValueError) as e:
        problems.append(f"invalid condition metadata: {type(e).__name__}")

    expected = {(c, pid, si) for c in conds for pid, _, _ in sb.PROMPTS
                for si in range(n_per_prompt + (shoe_extra if pid == "A1_shoes" else 0))}
    rows, bad = sb.read_jsonl(d / "gen.jsonl")
    keys = [(r.get("cond"), r.get("prompt_id"), r.get("sample")) for r in rows]
    uniq = set(keys)
    if bad:
        problems.append(f"{bad} unreadable generation line(s)")
    if len(keys) != len(uniq):
        problems.append(f"{len(keys) - len(uniq)} duplicate generation rows")
    if expected - uniq:
        problems.append(f"generation misses {len(expected - uniq)} of {len(expected)} rows")
    if uniq - expected:
        problems.append(f"generation has {len(uniq - expected)} unexpected rows")
    for r in rows:
        c = meta.get("contrast_multiple_by_condition", {}).get(r.get("cond"))
        if r.get("k") != k or r.get("contrast_multiple") != c:
            problems.append("generation row layer/contrast metadata disagrees with meta.json")
            break

    tf = sb.read_json(d / "tf.json")
    missing_tf = set(conds) - set(tf)
    extra_tf = set(tf) - set(conds)
    if missing_tf:
        problems.append(f"teacher-forced file misses {len(missing_tf)} of {len(conds)} conditions")
    if extra_tf:
        problems.append(f"teacher-forced file has {len(extra_tf)} unexpected conditions")
    gate = meta.get("gate")
    if gate is None:
        problems.append("instrument gate result is missing")
    elif not gate.get("ok"):
        problems.append("instrument gate failed: " + "; ".join(gate.get("failed", [])))
    return dict(tf=f"{len(conds) - len(missing_tf)}/{len(conds)}", gen=f"{len(uniq & expected)}/{len(expected)}",
                gate="none" if gate is None else ("ok" if gate.get("ok") else "FAILED"),
                device=meta.get("device", "?"), problems=problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--models", nargs="*", help="result directory names (org__name); default: every directory under --results")
    ap.add_argument("--no-extra", action="store_true", help="expect no low-dose control conditions (laptop runs)")
    ap.add_argument("--layer-sweep", action="store_true", help="verify one layer-sweep output root (six conditions/model)")
    ap.add_argument("--layer", help="depth_020, depth_030, depth_070, depth_085 or reference; required with --layer-sweep")
    ap.add_argument("--n-per-prompt", type=int, default=3)
    ap.add_argument("--shoe-extra", type=int, default=9)
    a = ap.parse_args()
    if a.layer_sweep and not a.layer:
        ap.error("--layer is required with --layer-sweep")
    if a.layer and not a.layer_sweep:
        ap.error("--layer requires --layer-sweep")
    root = Path(a.results)
    names = a.models or sorted(p.name for p in root.iterdir() if p.is_dir())
    worst = 0
    print(f"{'model':40s} {'tf':>7s} {'gen rows':>10s} {'gate':>7s} {'device':>7s}  status")
    for n in names:
        d = root / n
        if not d.is_dir():
            print(f"{n:40s} {'-':>7s} {'-':>10s} {'-':>7s} {'-':>7s}  MISSING directory")
            worst = 1
            continue
        r = (check_layer_model(d, a.n_per_prompt, a.shoe_extra) if a.layer_sweep
             else check_model(d, a.n_per_prompt, a.shoe_extra, not a.no_extra))
        status = "OK" if not r["problems"] else "INCOMPLETE: " + "; ".join(r["problems"])
        worst |= bool(r["problems"])
        print(f"{n:40s} {r['tf']:>7s} {r['gen']:>10s} {r['gate']:>7s} {r['device']:>7s}  {status}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
