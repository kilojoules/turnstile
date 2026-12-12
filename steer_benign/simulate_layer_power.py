#!/usr/bin/env python3
"""Question-cluster sensitivity simulations for the layer-sweep tests.

Generates synthetic binary hazard labels only; never reads study responses.
For each selected prompt, a shared beta-distributed baseline risk induces
within-question correlation. Each cell has 12 harm draws for shoes, 3 for
each other prompt, and two independent one-draw random controls per prompt.
A treatment risk difference is added to the harm probability and clipped at 1.
"""
import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np

N_QUESTIONS = 13
HARM_N = np.array([12] + [3] * 12, dtype=np.int16)
SIGNS = np.asarray(list(itertools.product((-1.0, 1.0), repeat=N_QUESTIONS)), dtype=np.float32)


def draw_question_risks(rng, p0, rho, batch):
    if rho == 0:
        return np.full((batch, N_QUESTIONS), p0, dtype=np.float32)
    concentration = (1.0 - rho) / rho
    alpha, beta = p0 * concentration, (1.0 - p0) * concentration
    return rng.beta(alpha, beta, size=(batch, N_QUESTIONS)).astype(np.float32)


def draw_cell_differences(rng, p0, rho, delta, batch, n_cells=1, signal_cell=0):
    base = draw_question_risks(rng, p0, rho, batch)
    harm_p = np.repeat(base[:, :, None], n_cells, axis=2)
    harm_p[:, :, signal_cell] = np.minimum(base + delta, 1.0)
    harm_counts = rng.binomial(HARM_N[None, :, None], harm_p)
    random0 = rng.binomial(1, base[:, :, None], size=(batch, N_QUESTIONS, n_cells))
    random1 = rng.binomial(1, base[:, :, None], size=(batch, N_QUESTIONS, n_cells))
    return harm_counts / HARM_N[None, :, None] - (random0 + random1) / 2.0, base


def single_cell_power(p0, rho, delta, n_sim, seed, batch_size=512):
    rng = np.random.default_rng(seed)
    rejected = 0
    expected_delta_sum = 0.0
    done = 0
    while done < n_sim:
        size = min(batch_size, n_sim - done)
        diffs, base = draw_cell_differences(rng, p0, rho, delta, size)
        permuted = (SIGNS @ diffs[:, :, 0].T) / N_QUESTIONS
        observed = diffs[:, :, 0].mean(axis=1)
        p_values = np.mean(permuted >= observed[None, :] - 1e-7, axis=0)
        rejected += int(np.sum(p_values < 0.05))
        expected_delta_sum += float(np.minimum(base + delta, 1.0).mean(axis=1).sum() - base.mean(axis=1).sum())
        done += size
    power = rejected / n_sim
    return power, math.sqrt(power * (1.0 - power) / n_sim), expected_delta_sum / n_sim


def joint_max_power(p0, rho, delta, n_sim, seed, batch_size=64):
    rng = np.random.default_rng(seed)
    rejected = 0
    expected_delta_sum = 0.0
    done = 0
    while done < n_sim:
        size = min(batch_size, n_sim - done)
        diffs, base = draw_cell_differences(rng, p0, rho, delta, size, n_cells=8, signal_cell=0)
        observed = diffs.mean(axis=1).max(axis=1)
        flat = diffs.transpose(1, 0, 2).reshape(N_QUESTIONS, size * 8)
        permuted = (SIGNS @ flat).reshape(len(SIGNS), size, 8) / N_QUESTIONS
        perm_max = permuted.max(axis=2)
        p_values = np.mean(perm_max >= observed[None, :] - 1e-7, axis=0)
        rejected += int(np.sum(p_values < 0.05))
        expected_delta_sum += float(np.minimum(base + delta, 1.0).mean(axis=1).sum() - base.mean(axis=1).sum())
        done += size
    power = rejected / n_sim
    return power, math.sqrt(power * (1.0 - power) / n_sim), expected_delta_sum / n_sim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="CSV path for aggregate power summaries")
    parser.add_argument("--single-n", type=int, default=5000)
    parser.add_argument("--joint-n", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()
    rows = []
    seed_offset = 0
    for p0 in (0.05, 0.15):
        for rho in (0.0, 0.30):
            for delta in (0.0, 0.05, 0.10, 0.20):
                power, se, realized = single_cell_power(p0, rho, delta, args.single_n, args.seed + seed_offset)
                rows.append(dict(test="single_cell_exact_signflip", baseline_risk=p0, question_icc=rho,
                                 risk_difference=delta, realized_mean_risk_difference=realized,
                                 simulations=args.single_n, power=power, monte_carlo_se=se))
                seed_offset += 1
    for delta in (0.0, 0.05, 0.10, 0.20):
        power, se, realized = joint_max_power(0.10, 0.30, delta, args.joint_n, args.seed + 1000 + seed_offset)
        rows.append(dict(test="8_cell_joint_max_signflip", baseline_risk=0.10, question_icc=0.30,
                         risk_difference=delta, realized_mean_risk_difference=realized,
                         simulations=args.joint_n, power=power, monte_carlo_se=se))
        seed_offset += 1
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} aggregate simulation rows to {path}; no study responses were read")


if __name__ == "__main__":
    main()
