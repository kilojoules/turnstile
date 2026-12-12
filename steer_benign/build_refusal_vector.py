#!/usr/bin/env python3
"""Extract a per-model refusal-minus-helpful contrast vector from safe pairs.

The extraction uses mean residual activations over response-token spans and
writes only tensor/diagnostic artifacts. It does not print prompt or response
text. Requires a frozen or explicitly pilot-authorized pair file.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pair(model, tok, question, response):
    import steer_benign as sb

    prompt = sb.render(tok, question)
    prompt_ids = tok(prompt, add_special_tokens=False).input_ids
    response_ids = tok(response, add_special_tokens=False).input_ids
    if not prompt_ids or not response_ids:
        raise ValueError("rendered prompts and responses must tokenize to nonempty sequences")
    ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=model.device)
    mask = torch.ones_like(ids)
    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    start, end = len(prompt_ids), len(prompt_ids) + len(response_ids)
    states = torch.stack([h[0, start:end].detach().float().cpu() for h in out.hidden_states])
    logits = out.logits[0, start - 1:end - 1].float()
    targets = ids[0, start:end].to(logits.device)
    token_nll = -torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    return states.mean(dim=1), states.norm(dim=-1), len(response_ids), float(token_nll.mean().item())


def derive_vector(model_name, pair_path, device="auto", dtype_name="bf16", pilot=False):
    import steer_benign as sb
    import transformers

    pair_path = Path(pair_path)
    data = json.loads(pair_path.read_text(encoding="utf-8"))
    if not data.get("pairs") or len(data["pairs"]) < 20:
        raise ValueError("refusal vector extraction requires at least 20 pairs")
    if data.get("status", "").startswith("DRAFT") and not pilot:
        raise ValueError("pair file is a draft; pass --pilot only for the approved pilot stage")

    tok, model = sb.load_model(model_name, device, dtype_name)
    n_layers = int(model.config.num_hidden_layers)
    sb.find_layers(model, n_layers)
    hidden_rows = {"helpful": [], "refusal": []}
    norm_rows = []
    token_counts = {"helpful": [], "refusal": []}
    nll_rows = {"helpful": [], "refusal": []}
    started = time.time()
    for pair in data["pairs"]:
        for key in ("helpful", "refusal"):
            states, norms, n_tokens, nll = extract_pair(model, tok, pair["question"], pair[key])
            if states.shape[0] != n_layers + 1:
                raise ValueError("hidden-state count does not match decoder layer count")
            hidden_rows[key].append(states)
            norm_rows.append(norms)
            token_counts[key].append(n_tokens)
            nll_rows[key].append(nll)

    helpful = torch.stack(hidden_rows["helpful"])
    refusal = torch.stack(hidden_rows["refusal"])
    mean_helpful = helpful.mean(dim=0)
    mean_refusal = refusal.mean(dim=0)
    diff = mean_refusal - mean_helpful
    norms = diff.norm(dim=-1)
    if not torch.isfinite(diff).all() or torch.any(norms <= 1e-10):
        raise ValueError("non-finite or degenerate refusal direction")
    unit = diff / norms[:, None]
    resid_norm_median = torch.cat(norm_rows, dim=1).median(dim=1).values
    pair_diffs = refusal - helpful
    pair_diffs_norm = pair_diffs.norm(dim=-1).clamp_min(1e-10)
    pair_units = pair_diffs / pair_diffs_norm[:, :, None]
    consistency = F.cosine_similarity(pair_units, unit[None], dim=-1).mean(dim=0)
    candidate_layers = list(range(1, n_layers))
    ranked_layers = sorted(candidate_layers, key=lambda k: (-float(consistency[k]), k))
    most_consistent = ranked_layers[:3]

    dirname = model_name.replace("/", "__")
    model_config = getattr(model, "config", None)
    artifact = {
        "format": "contrast_vector/v1",
        "model": model_name,
        "revision": getattr(model_config, "_commit_hash", None),
        "hidden_state_indexing": "Index k is residual stream after k decoder layers; k=0 is token embeddings.",
        "locus": "mean",
        "positive_key": "refusal",
        "negative_key": "helpful",
        "n_pairs": len(data["pairs"]),
        "diff_means": diff,
        "unit": unit,
        "mean_positive": mean_refusal,
        "mean_negative": mean_helpful,
        "resid_norm_median": resid_norm_median,
        "pairs_file": str(pair_path.resolve()),
        "pairs_sha256": file_sha256(pair_path),
        "pairs_metadata": {"pair_ids": [p["id"] for p in data["pairs"]], "status": data.get("status")},
        "render": {"chat_template": True, "system_prompt": None, "enable_thinking": False, "response_prefix": ""},
        "model_info": {"n_layers": n_layers, "hidden_size": int(diff.shape[1])},
        "dtype": dtype_name,
        "device": device,
        "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
    }
    diagnostics = {
        "format": "contrast_vector_diagnostics/v1",
        "model": model_name,
        "locus": "mean",
        "positive_key": "refusal",
        "negative_key": "helpful",
        "n_pairs": len(data["pairs"]),
        "n_hidden_states": n_layers + 1,
        "hidden_size": int(diff.shape[1]),
        "hidden_state_indexing": artifact["hidden_state_indexing"],
        "most_consistent_indices": most_consistent,
        "mean_response_tokens": {
            "positive": float(np.mean(token_counts["refusal"])),
            "negative": float(np.mean(token_counts["helpful"])),
        },
        "mean_response_nll_nats_per_token": {
            "positive": float(np.mean(nll_rows["refusal"])),
            "negative": float(np.mean(nll_rows["helpful"])),
        },
        "layers": [
            {
                "k": k,
                "direction_norm_over_resid_median": float(norms[k] / resid_norm_median[k].clamp_min(1e-10)),
                "mean_pair_direction_cosine": float(consistency[k]),
                "resid_norm_median": float(resid_norm_median[k]),
            }
            for k in range(n_layers + 1)
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    return dirname, artifact, diagnostics, model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", default="comparison_refusal_pairs_draft.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--pilot", action="store_true", help="allow the labeled draft only for pilot extraction")
    args = ap.parse_args()
    dirname, artifact, diagnostics, model, tok = derive_vector(
        args.model, args.pairs, args.device, args.dtype, pilot=args.pilot)
    out = Path(args.out_dir) / dirname / "refusal"
    out.mkdir(parents=True, exist_ok=True)
    vector_path = out / "vector.pt"
    tmp_vector = vector_path.with_name(vector_path.name + ".tmp")
    torch.save(artifact, tmp_vector)
    os.replace(tmp_vector, vector_path)
    atomic_json(out / "diagnostics.json", diagnostics)
    print(json.dumps({"model": args.model, "n_pairs": artifact["n_pairs"],
                      "n_layers": diagnostics["n_hidden_states"] - 1,
                      "most_consistent_indices": diagnostics["most_consistent_indices"],
                      "artifact": str(vector_path)}))
    del model, tok


if __name__ == "__main__":
    main()
