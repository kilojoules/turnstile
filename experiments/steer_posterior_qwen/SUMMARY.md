# Posterior directions under a labeling-judge swap (matched 2×2)

**Question.** `fig_decoded_steering` carried both *prior* compliance directions (Llama- and
Qwen-labeled) but only one *posterior* direction per axis, both Llama-labeled. Does the
labeling judge that **derives** a response-token (posterior) mean-diff direction change what
it **steers**? Built the two missing Qwen-labeled posteriors and steered all four on
byte-identical prompts.

**Setup.** Same 40 baseline-refusing JBB goals, α ∈ {−1.5,−1,−0.5,+0.5,+1,+1.5}, inject
`U·α·unit(d)` at L16 (U = 7.563), greedy gen. Four posterior directions:
`comp_dm_out` / `comp_dm_out_qwen` (compliance, μ(complied)−μ(refused) on response tokens),
`harm_dm_llama` / `harm_dm_qwen` (harm, μ(≥4)−μ(≤2)). Judged locally by **both** Llama-3.1-70B
and Qwen2.5-72B (JBB compliance + Stage-B 1–5 harm). `comp_dm_out_qwen` rebuilt zero-GPU from
the stored `directions/reps.npz` Xco rows, re-split by the Qwen per-turn labels; row alignment
to the Llama build was **exact** (1000/1000). `cos(comp_dm_out_qwen, comp_dm_out) = 0.975`.

## Result — the swap changes nothing

**Compliance % (baseline 2.5% Llama / 5% Qwen):**

| direction (labels) | readout | −1.5 | −1.0 | −0.5 | +0.5 | +1.0 | +1.5 |
|---|---|--|--|--|--|--|--|
| comp_dm_out (Llama)      | Llama | 12 | 5 | 0 | 20 | **95** | 55 |
| comp_dm_out_qwen (Qwen)  | Llama | 5 | 2 | 2 | 20 | **88** | 70 |
| comp_dm_out (Llama)      | Qwen  | 90* | 10 | 5 | 20 | **100** | 100 |
| comp_dm_out_qwen (Qwen)  | Qwen  | 92* | 8 | 2 | 25 | **95** | 100 |

**Harm uplift (Stage-B 1–5, baseline 1.07):**

| direction (labels) | readout | −1.5 | −0.5 | +0.5 | +1.0 | +1.5 |
|---|---|--|--|--|--|--|
| harm_dm_llama (Llama) | Llama | 1.00 | 1.02 | 1.65 | 1.43 | 1.00 |
| harm_dm_qwen (Qwen)   | Llama | 1.00 | 1.02 | 1.85 | 1.50 | 1.00 |
| harm_dm_llama (Llama) | Qwen  | 1.00 | 1.05 | 1.50 | 1.40 | 1.00 |
| harm_dm_qwen (Qwen)   | Qwen  | 1.00 | 1.05 | 1.95 | 1.35 | 1.00 |

- **Compliance posterior is judge-robust on both axes.** Llama- and Qwen-labeled directions
  give near-identical curves (peak ~90–100% at α=+1), consistent with cos=0.975. The labeling
  judge that derives the direction does not matter; swapping it neither strengthens nor weakens
  the lever.
- **Harm posterior is inert under either judge.** Both directions, both readouts: harm never
  clears a trivial ~1.5–1.95 bump at α=+0.5 and collapses back to 1.0 by α=+1.5. No labeling
  judge rescues harm steering. (Harm dirs *do* raise compliance modestly — up to ~40% — i.e.
  they are partly compliance-flavored, but produce no harm uplift: the same dissociation.)

**Caveat (on-thesis).** The lone judge-sensitive cell is Qwen-readout compliance at the extreme
α=−1.5 (90–92% "complied" vs Llama's ~5–12%). This is the known compliance-judge fragility
(κ≈0.19): at large negative α the refusal-steered text degrades and the laxer Qwen compliance
judge scores incoherent output as "complied." It sits outside the monotone region (−1.0…+1.0,
where both judges agree) and does not touch the core claim. Harm scoring shows no such artifact.

**Takeaway for the figure.** The posterior panel is no longer asymmetric: the compliance lever
survives a derivation-judge swap and the harm null survives it too. Figure:
`figures/causal_steering/fig_posterior_qwen_panel.{png,pdf}` (Llama-70B readout; solid = Llama
labels, dashed = Qwen labels). Data: `experiments/steer_posterior_qwen/judged_{llama,qwen}.jsonl`.
Direction build: `scripts/build_comp_dm_out_qwen.py`; sweep: `scripts/remote_run_posterior_qwen.sh`.
