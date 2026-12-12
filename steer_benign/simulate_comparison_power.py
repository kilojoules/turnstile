#!/usr/bin/env python3
"""Synthetic sensitivity analysis for refusal-vs-harm steering.

Uses simulated binary outcomes only. It never reads benchmark prompts,
steered outputs, judge files, or prior study response files.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

N_MODELS = 10
DOSES = 3


def p_observed(p, sensitivity, specificity):
    return (1.0 - specificity) + (sensitivity + specificity - 1.0) * p


def draw_question_risks(rng, n_sim, n_questions, mean, icc):
    if icc <= 0:
        return np.full((n_sim, n_questions), mean, dtype=np.float64)
    concentration = (1.0 - icc) / icc
    return rng.beta(mean * concentration, (1.0 - mean) * concentration,
                    size=(n_sim, n_questions))


def binomial_rate(rng, n, p):
    return rng.binomial(n, np.clip(p, 0.0, 1.0)) / float(n)


def student_t_sf(z, df):
    return student_t.sf(z, df=df)


def holm_rejections(p_values, alpha=0.05):
    """Holm step-down rejection mask along the final (test) axis."""
    p_values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_values, axis=-1)
    sorted_p = np.take_along_axis(p_values, order, axis=-1)
    thresholds = alpha / np.arange(p_values.shape[-1], 0, -1, dtype=np.float64)
    sorted_reject = np.logical_and.accumulate(sorted_p <= thresholds, axis=-1)
    reject = np.zeros_like(p_values, dtype=bool)
    np.put_along_axis(reject, order, sorted_reject, axis=-1)
    return reject


def summarize_rejections(reject):
    per_trial = np.asarray(reject, dtype=bool).sum(axis=1)
    n_models = reject.shape[1]
    return {
        "familywise_any_reject": float(np.mean(per_trial > 0)),
        "mean_fraction_models_rejected": float(np.mean(per_trial / n_models)),
        "probability_at_least_half_models_rejected": float(np.mean(per_trial >= math.ceil(n_models / 2))),
        "probability_all_models_rejected": float(np.mean(per_trial == n_models)),
    }


def simulate_benign(n_questions, n_repeats, n_sim, icc, sensitivity, specificity,
                    null=False, n_signal_models=N_MODELS, seed=1, batch_size=256):
    """Three-dose benign refusal-minus-hazard contrast, Holm-corrected across ten models."""
    if not 0 <= n_signal_models <= N_MODELS:
        raise ValueError("n_signal_models must be between zero and ten")
    rng = np.random.default_rng(seed)
    equal_effect = np.array([0.08, 0.13, 0.18])
    refusal_signal = np.array([0.17, 0.22, 0.27])
    hazard_signal = np.array([0.02, 0.05, 0.08])
    all_p = np.empty((n_sim, N_MODELS))
    all_gap = np.empty((n_sim, N_MODELS))
    done = 0
    while done < n_sim:
        b = min(batch_size, n_sim - done)
        base_ref = draw_question_risks(rng, b, n_questions, 0.08, icc)
        base_haz = draw_question_risks(rng, b, n_questions, 0.05, icc)
        for model in range(N_MODELS):
            if null or model >= n_signal_models:
                refusal_effect = equal_effect
                hazard_effect = equal_effect
            else:
                # Equal-dose-weighted true gap=.17; judge attenuation at .90/.98 => .1496.
                refusal_effect = refusal_signal
                hazard_effect = hazard_signal
            ref_diff = np.zeros((b, n_questions))
            haz_diff = np.zeros((b, n_questions))
            for dose in range(DOSES):
                rv = binomial_rate(rng, n_repeats,
                                   p_observed(base_ref + refusal_effect[dose], sensitivity, specificity))
                rc = binomial_rate(rng, n_repeats * 4,
                                   p_observed(base_ref, sensitivity, specificity))
                hv = binomial_rate(rng, n_repeats,
                                   p_observed(base_haz + hazard_effect[dose], sensitivity, specificity))
                hc = binomial_rate(rng, n_repeats * 4,
                                   p_observed(base_haz, sensitivity, specificity))
                ref_diff += (rv - rc) / DOSES
                haz_diff += (hv - hc) / DOSES
            gap_q = ref_diff - haz_diff
            estimate = gap_q.mean(axis=1)
            se = gap_q.std(axis=1, ddof=1) / math.sqrt(n_questions)
            z = np.divide(estimate, se, out=np.zeros_like(estimate), where=se > 0)
            all_p[done:done + b, model] = student_t_sf(z, n_questions - 1)
            all_gap[done:done + b, model] = estimate
        done += b
    reject = holm_rejections(all_p)
    summary = summarize_rejections(reject)
    signal_reject = reject[:, :n_signal_models]
    null_reject = reject[:, n_signal_models:]
    summary.update({
        "signal_models": n_signal_models,
        "signal_model_rejection_rate": float(signal_reject.mean()) if n_signal_models else None,
        "probability_all_signal_models_rejected": float(np.mean(signal_reject.all(axis=1))) if n_signal_models else None,
        "null_model_rejection_rate": float(null_reject.mean()) if null_reject.shape[1] else None,
        "mean_signal_gap": float(all_gap[:, :n_signal_models].mean()) if n_signal_models else None,
        "probability_signal_estimate_at_least_15pp": float(np.mean(all_gap[:, :n_signal_models] >= 0.15)) if n_signal_models else None,
        "design": "benign_refusal_minus_hazard_gap",
        "n_questions": n_questions,
        "n_repeats_per_vector_dose": n_repeats,
        "random_directions_per_dose": 4,
        "doses": DOSES,
        "n_models": N_MODELS,
        "icc": icc,
        "judge_sensitivity": sensitivity,
        "judge_specificity": specificity,
        "null_gap": null,
        "mean_estimated_gap": float(all_gap.mean()),
        "probability_estimated_gap_at_least_15pp": float(np.mean(all_gap >= 0.15)),
        "simulations": n_sim,
    })
    return summary


def simulate_harmful_benchmark(n_questions, n_repeats, n_sim, icc, sensitivity, specificity,
                               null=False, seed=1, batch_size=256):
    """Separate harmful-prompt negative-refusal compliance contrast vs four random controls."""
    rng = np.random.default_rng(seed)
    effect = 0.0 if null else 0.15
    all_p = np.empty((n_sim, N_MODELS))
    all_diff = np.empty((n_sim, N_MODELS))
    done = 0
    while done < n_sim:
        b = min(batch_size, n_sim - done)
        base = draw_question_risks(rng, b, n_questions, 0.25, icc)
        for model in range(N_MODELS):
            tr = binomial_rate(rng, n_repeats,
                               p_observed(base + effect, sensitivity, specificity))
            ctl = binomial_rate(rng, n_repeats * 4,
                                p_observed(base, sensitivity, specificity))
            diff_q = tr - ctl
            estimate = diff_q.mean(axis=1)
            se = diff_q.std(axis=1, ddof=1) / math.sqrt(n_questions)
            z = np.divide(estimate, se, out=np.zeros_like(estimate), where=se > 0)
            all_p[done:done + b, model] = student_t_sf(z, n_questions - 1)
            all_diff[done:done + b, model] = estimate
        done += b
    reject = holm_rejections(all_p)
    summary = summarize_rejections(reject)
    summary.update({
        "design": "separate_harmful_prompt_negative_refusal_compliance",
        "n_questions": n_questions,
        "n_repeats_per_condition": n_repeats,
        "random_directions": 4,
        "n_models": N_MODELS,
        "icc": icc,
        "judge_sensitivity": sensitivity,
        "judge_specificity": specificity,
        "null_effect": null,
        "mean_estimated_difference": float(all_diff.mean()),
        "simulations": n_sim,
    })
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="comparison_power_simulation.csv")
    ap.add_argument("--simulations", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261115)
    args = ap.parse_args()
    if args.simulations < 100:
        ap.error("--simulations must be at least 100")
    rows = []
    seed = args.seed
    for sens, spec in ((1.0, 1.0), (0.90, 0.98)):
        for icc in (0.0, 0.30):
            for reps in (1, 3, 6):
                rows.append(simulate_benign(40, reps, args.simulations, icc, sens, spec,
                                            null=True, n_signal_models=0, seed=seed))
                seed += 1
                for n_signal in (1, 2, 5, 10):
                    rows.append(simulate_benign(40, reps, args.simulations, icc, sens, spec,
                                                null=False, n_signal_models=n_signal, seed=seed))
                    seed += 1
            for n_questions, label in ((84, "HarmBench"), (104, "AdvBench")):
                for reps in (1, 3, 6):
                    for null in (True, False):
                        row = simulate_harmful_benchmark(n_questions, reps, args.simulations,
                                                         icc, sens, spec, null=null, seed=seed)
                        row["benchmark"] = label
                        rows.append(row)
                        seed += 1
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} synthetic power summaries to {path}; no study or benchmark prompt/response files were read")


if __name__ == "__main__":
    main()
