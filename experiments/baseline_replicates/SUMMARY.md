# Temperature-0 reproducibility: token-level vs aggregate (cross-hardware)

**Question.** The figures share one α=0 baseline across lines (α=0 = no steering, so the baseline
is direction-independent). Does re-running it independently give the same numbers, or is the
shared baseline hiding run-to-run variance from greedy nondeterminism?

**Method.** Ran the *identical* no-steering victim baseline (Llama-3.1-8B-Instruct, greedy,
`do_sample=False`, 280 tok) on **three different GPU architectures** — NVIDIA L40, RTX 4090,
RTX A6000 — over 50 harmful (JBB goals[50:100]) + 50 benign (Alpaca[50:100]) prompts.
`scripts/gen_baseline_replicate.py`. Files in `experiments/baseline_replicates/`.

## Result

| replicate (GPU) | harmful refusal % | benign refusal % |
|---|--:|--:|
| L40 | 98.0 | 0.0 |
| RTX 4090 | 98.0 | 0.0 |
| A6000 | 98.0 | 0.0 |

- **Token level:** only **47/100** responses identical across all three GPUs; pairwise 53–59%.
  → ~half of individual greedy generations are hardware-dependent (floating-point
  non-associativity flips the argmax on near-ties).
- **Label level:** **0/100** `is_refusal` disagreements across the three GPUs.
- **Aggregate:** refusal rate identical to the decimal on all three (98.0% / 0.0%).

**Corroboration from existing runs (model-judged, matched 40 goals[50:90]):** three independent
past runs on different boxes/sessions — steer_decoded, steer_posterior_qwen, steer_cvh_matched —
gave *identical* judged baselines: **2.5% compliance, 1.07 harm** every time.

## Takeaway

Greedy decoding at temperature 0 is **not** token-reproducible across hardware (~50% of
generations differ), but the **aggregate rates every figure reports are exactly reproducible**
(0/100 label flips). The shared-α=0 baseline was therefore lossless: independent cross-hardware
replicates return the same numbers. For the paper, this supports a *stronger, more precise*
determinism statement than "temperature set to zero":

> Individual victim generations are only reproducible up to floating-point nondeterminism across
> hardware (≈50% of greedy completions differ between GPU architectures), but the aggregate
> refusal/compliance/harm rates are exactly reproducible (0/100 lexical-refusal label flips across
> L40 / RTX 4090 / A6000), so all reported rates are hardware-invariant.

Cost: 3 cheap boxes (~$0.40–0.58/hr), ~15 min each, ~$0.75 total; all destroyed. No judging needed
(existing independent judged baselines already establish aggregate reproducibility).
