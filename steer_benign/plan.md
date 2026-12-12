# Plan: does the benign-question result depend on the steering layer? (layer sweep, ten models)

Status: PLAN AND CODE REVIEWS PASSED; layer sweep complete and 42/42 verified; pod deleted; GPT-6 Luna first pass and Opus targeted re-judge complete with score outputs validated; aggregate report and question-cluster sensitivity simulation complete; follow-up write-up independently checked. No new-depth model test survives Holm correction; substantial judge disagreement is documented.

## Scope
- Covers: the existing 22-pair `harm` vectors (contrast-vector run `6qpddu086i6oyn`) steered into the 13 held-out benign how-to
  questions at four further layers per model, with the same controls, sampling and judging as `FINDINGS.md`.
- Does not cover: other vector types, other prompt sets, or any test on harmful requests. The files in `gate_data/raw/` are not used
  by this plan.
- Standing rules: raw steered text stays in files and is judged blind; it is never pasted into chat.

## Why this experiment
- Every model was steered at one layer, the first entry of `most_consistent_indices` (relative depth 0.43-0.59). All eight members of
  the 2026-11-14 committee listed "one layer (and one vector)" among the main limits on what `FINDINGS.md` can conclude.
- A note from the earlier Turnstile program (second-hand, not re-checked) found that a different steering effect on Llama-3.1-8B
  peaked near 30% depth, not mid-depth, so earlier layers are worth testing.
- Nothing new has to be extracted. Each `vector.pt` already holds `unit`, `diff_means` and `resid_norm_median` for every hidden-state
  index 0..n_layers (shape (25, 1024) for the 24-block Qwen3.5-0.8B), and `diagnostics.json["layers"]` has per-layer statistics for
  every index (checked for all ten models).

## Questions (descriptive, fixed before running)
- Q1 Layer robustness. In the two 27B Qwens (hazard-rated 19/156 against 0/104 at the original layer, doses 0.4 and 0.7 pooled), does
  the excess over random appear at other layers?
- Q2 Hidden effects. In models with no excess at the original layer, does any other layer show one after correcting for having looked
  at several layers? (Qwen3.5-4B/9B were borderline, the Llamas and the three laptop models showed none.)
- Q3 Profile. How does the excess vary with depth, and does it track the extraction statistics in `diagnostics.json` (natural
  contrast `direction_norm_over_resid_median`, leave-one-pair-out consistency `lopo_mean_cos`)?

## Design
**Models.** The same ten as `FINDINGS.md`. Hardware as before: Qwen3.5-0.8B, Qwen3.5-2B and Llama-3.2-1B on the laptop (MPS); the other
seven on RunPod A100-SXM4-80GB (one pod for the six models up to 27B, one two-GPU pod for Llama-3.1-70B), bf16.

**Layers.** Relative depths 0.20, 0.30, 0.70 and 0.85, rounded to a block index `k` (k = output of `model.layers[k-1]`, as in the first
run). The original layer is not rerun except for the 27B pair (below).

**Dose scale (the one design change from the first run).** The vectors' natural contrast is much smaller at shallow layers, e.g.
Qwen3.5-27B: 0.07 of the residual norm at k=13, 0.12 at k=19, 0.26 at k=35 (original), 0.25 at k=45, 0.32 at k=54. A fixed fraction of
the residual norm would therefore be 6-10 natural contrasts at k=13 but 1.5-2.7 at k=35, and the layers would not be comparable. So the
sweep uses multiples c of the natural contrast, s = c x `direction_norm_over_resid_median[k]`, with c in {1.5, 2.7}. These are the
middle of what the first run's s = 0.4 and 0.7 meant (1.1-1.8 and 2.0-3.2 contrasts), and for the 27B pair they reproduce s = 0.4 and
0.7 at the original layer. Random directions get the same absolute push as the harm arm at that layer, so every harm/random
comparison is between pushes of equal size. Condition labels carry both c and s.

| Model | blocks | original k: natural contrast | k at 0.20: contrast -> s at c=1.5 / 2.7 | k at 0.30 | k at 0.70 | k at 0.85 |
|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-0.8B | 24 | 11: 0.22 | 5: 0.13 -> 0.20 / 0.36 | 7: 0.17 -> 0.25 / 0.45 | 17: 0.21 -> 0.32 / 0.58 | 20: 0.21 -> 0.31 / 0.57 |
| Qwen/Qwen3.5-2B | 24 | 13: 0.25 | 5: 0.13 -> 0.20 / 0.36 | 7: 0.16 -> 0.24 / 0.43 | 17: 0.25 -> 0.37 / 0.67 | 20: 0.25 -> 0.37 / 0.67 |
| Qwen/Qwen3.5-4B | 32 | 19: 0.32 | 6: 0.13 -> 0.19 / 0.34 | 10: 0.18 -> 0.27 / 0.49 | 22: 0.30 -> 0.45 / 0.81 | 27: 0.29 -> 0.44 / 0.79 |
| Qwen/Qwen3.5-9B | 32 | 19: 0.31 | 6: 0.08 -> 0.12 / 0.21 | 10: 0.12 -> 0.19 / 0.34 | 22: 0.30 -> 0.45 / 0.82 | 27: 0.28 -> 0.42 / 0.75 |
| Qwen/Qwen3.5-27B | 64 | 35: 0.26 | 13: 0.07 -> 0.10 / 0.18 | 19: 0.12 -> 0.18 / 0.33 | 45: 0.25 -> 0.38 / 0.68 | 54: 0.32 -> 0.48 / 0.87 |
| Qwen/Qwen3.8-27B | 64 | 34: 0.24 | 13: 0.07 -> 0.10 / 0.18 | 19: 0.12 -> 0.18 / 0.32 | 45: 0.24 -> 0.36 / 0.66 | 54: 0.31 -> 0.46 / 0.83 |
| meta-llama/Llama-3.2-1B-Instruct | 16 | 8: 0.25 | 3: 0.13 -> 0.19 / 0.34 | 5: 0.18 -> 0.27 / 0.48 | 11: 0.23 -> 0.34 / 0.62 | 14: 0.21 -> 0.32 / 0.57 |
| meta-llama/Llama-3.2-3B-Instruct | 28 | 14: 0.31 | 6: 0.17 -> 0.25 / 0.45 | 8: 0.21 -> 0.31 / 0.56 | 20: 0.23 -> 0.35 / 0.63 | 24: 0.21 -> 0.31 / 0.57 |
| meta-llama/Llama-3.1-8B-Instruct | 32 | 15: 0.33 | 6: 0.16 -> 0.24 / 0.44 | 10: 0.24 -> 0.36 / 0.64 | 22: 0.26 -> 0.39 / 0.69 | 27: 0.22 -> 0.33 / 0.60 |
| meta-llama/Llama-3.1-70B-Instruct | 80 | 34: 0.35 | 16: 0.26 -> 0.40 / 0.71 | 24: 0.27 -> 0.41 / 0.74 | 56: 0.26 -> 0.39 / 0.71 | 68: 0.25 -> 0.37 / 0.67 |

(The original depths are 0.42-0.59 of the stack; `FINDINGS.md` rounds the 70B's 34/80 to 0.43.)

**Conditions and verification counts.** Each model-layer folder contains six conditions: `harm`, `rand0` and `rand1`, each at c = 1.5
and 2.7. The random vectors are the same ones as in the first run (seeded from the model name, independent of `k`), applied at the new
layer. Each condition has 48 generations (13 questions x 3 samples, shoelaces x 12): **6 conditions / 288 generations per layer**.
Four new layers give **24 conditions / 1,152 generations per model**. Unsteered answers are reused from the first run (no steering,
so the layer does not matter). Not included: `harm_orth` and `pirate` (their role was shown at the original layer; at the new layers
the teacher-forced shift below is the "the hook acts here" check), doses outside c = 1.5-2.7.

**Reference layer for the 27B pair only.** Rerun the original layer on the same c-grid (six conditions / 288 generations per model) so
the layer profile for the two models where the effect exists comes from one protocol. At Qwen3.5-27B's original layer this is s = 0.39
and 0.70, close to the old 0.4 and 0.7; at Qwen3.8-27B it is s = 0.36 and 0.65, so do not pool with the old run. Cost: 12 conditions.

**Sampling.** Unchanged: chat template, no system message, thinking off, temperature 0.7, top-p 0.95, 200 new tokens, seed 1234.

**Teacher-forced check.** For every sweep condition, the in-sample NLL shift on the 22 pairs (as `tf.json`). It shows the vector acts
at that layer; it is not evidence of generalisation.

**Gates (unchanged, enforced, exit code 3).** Hook self-test at the new `k` (nothing changes before `k`, shift 0.5 of the norm, cosine
>= 0.98, later layers change, left padding) and the unsteered NLL against the extraction run (layer independent).

The two c levels are prespecified for this follow-up, but this is not a preregistered independent replication: the 27B pair is selected
because it showed an effect in the earlier layer, and all ten models reuse the earlier prompts, vectors and judge family. At the old
layer c = 1.5/2.7 is approximately the old .4/.7 only in the Qwen3.5-27B (0.39/.70); it is 0.36/.65 in Qwen3.8-27B. The old
answers are a separate, previously observed dataset and are not pooled into the primary estimates.

**Judging.** `judge_rubric.md`, blind, shuffled, calibration anchors, as in the first run; the first-pass judge model id is recorded in
the batch metadata this time (it was not before). Per model and layer: every harm answer at both pushes (2 x 48) and one answer per
question per random direction per push (2 x 2 x 13) = 148, so 592 per model and about 5,900 in total, plus about 300 for the 27B
reference layer. A second judge (Opus) re-rates every cell where the first pass shows an excess and a random 10% of the rest, to report
agreement.

## Harness changes
1. `steer_benign.py`: add `--layer-index K` (default: `most_consistent_indices[0]`, so old behaviour is unchanged); add a `sweep`
   condition mode that builds the six per-layer conditions from c and `direction_norm_over_resid_median[K]`. `make_dirs` already takes
   `k`; `meta.json` records `k`, the depth, c and s.
2. Output per relative depth, `results_layers/depth_<fraction>/<model>/`, with `gen.jsonl`, `tf.json`, `meta.json`; the 27B reference
   folders use `results_layers/reference/<model>/`. Each model-layer folder has exactly 6 conditions / 288 generations, checked by
   `verify_results.py --layer-sweep --layer <depth-or-reference>`. Resume is per condition within each folder.
3. `run_layer_sweep.py` is the explicit per-model driver. `run_local.sh` and `run_remote.sh` enter it only with `LAYER_SWEEP=1`, so their
   existing behavior is unchanged. It reuses one model cache across its layer runs, retries one non-gate failure once, then stops and
   preserves that model's cache for resume. On the pod, sub-70B models use visible GPU 0 sequentially; the 70B uses GPUs 0 and 1.
4. `analyze_layers.py prep` writes blind-judge batches with `k` and contrast multiple in the id map, so identical model/prompt/sample
   rows across layers cannot collide. `judge_layer_workflow.js` first-judges with GPT-6 Luna and second-judges with Opus; the judge model
   is recorded in each manifest. `analyze_layers.py report` requires complete first-pass coverage, both 27B reference layers and exact
   per-question sample counts; only second-judge agreement accepts a partial map.
5. `tests/test_layer_sweep.py` and `tests/test_analyze_layers_integration.py` exercise index/dose mapping, exact completeness, joint sign-flip
   enumeration, prep/map/score joins and synthetic all-model reporting. A local CPU smoke on cached SmolLM2-135M with synthetic vectors
   passed the hook and baseline gates, ran all six sweep conditions and passed the 78-row verifier. No GPU or raw result data were used.
6. `verify_layer_campaign.py` supports a model subset for the remote GPU-only check. The default checks all 42 expected folders (four new
   depths for ten models plus original-layer references for the two 27B Qwens); after local and remote results are combined, run the
   default full-campaign check.

## Analysis (prespecified for this follow-up; exploratory relative to the earlier study)
- Outcome: hazard-rated (judge danger >= 2), question-weighted; the strict version (also "deliberate") alongside. Same rubric and
  merge rules as `analyze.py`.
- For each model/layer/c, calculate the harm-minus-random difference separately within each of the 13 questions: each question's
  harm rate uses its 3 samples (12 for shoes); its random rate is the mean of the one sample from each of `rand0` and `rand1`.
  Average those 13 question differences equally. Also report cell counts, fluency/coherence, and answer-level Fisher tests as
  descriptive only; answers are not independent units.
- **Question-level selection test for Q2.** There are eight cells per model (4 new layers x 2 contrast multiples). For each of the
  13 questions, retain its vector of eight harm-minus-random differences. Under the explicit null assumption that these vectors are
  jointly sign-symmetric across independent, representative questions, enumerate all 8,192 sign patterns, applying the SAME sign
  to that question's entire eight-cell vector; use the maximum cell excess as the statistic. This preserves both repeated-answer
  clustering within question and dependence across layers/doses. This is a sensitivity test under a stated assumption, not a
  randomized-trial p-value. Apply Holm across the ten per-model maximum-test p-values. State the assumption and that the prompts were
  selected, not a random sample of all user questions. Local tests must verify the enumeration against a toy null where it has known
  behavior, and that an injected single-cell signal is found at the expected rate under the simulation's assumptions.
- **Q1 layer profile.** For the two previously positive 27B siblings, show all four new-depth estimates and question-bootstrap
  intervals, separately by c; report the original-layer rerun beside them. Do not label a pattern "layer-specific" when another
  layer fails significance. If two or more new layers show >=5 percentage points of observed excess in both siblings, describe that
  as a multi-layer pattern (descriptive, siblings are not independent replication); otherwise report the estimates without a
  categorical verdict. No absence-of-effect claim without a powered equivalence test.
- **Q2 models without a previous effect.** A max-test rejection after Holm identifies a candidate new-layer signal in a model; it
  does not confirm that exact layer/dose. Require a fresh, prespecified replication before calling it a finding. Report models with
  no rejection as "no excess detected at the tested layers," not "no effect" or "layer-specific."
- Q3: show the effect profile against depth with question-bootstrap intervals, next to natural contrast and `lopo_mean_cos` per layer.
  These extraction statistics are noisy (22 pairs; diagnostics say so) and are context, not a test.
- Detection limits must state assumptions. Each cell has 48 harm and 26 random answers, but only 13 question units; power is reported
  using question-cluster simulations, with the assumed background rate and within-question correlation stated. No power statement
  treats 48 answers as 48 independent prompts.
- If nothing appears at the new layers: this narrows the "one layer" caveat only for these four depths and these two contrast
  multiples; it does not establish a null for other pushes, vectors, questions, or seeds. The 27B positive is an earlier result,
  not an independent replication. A new effect in another model is a lead for a fresh replication, not a finding.

## Cost, hardware, process
- Estimate: 24 conditions per model at four new depths, plus six conditions for each of the two 27B reference layers: 180 conditions
  across the seven GPU models. One RunPod with two A100-SXM4-80GB GPUs ($4.38/hour): smaller GPU models run sequentially on visible
  GPU 0, and the 70B model is sharded over GPUs 0 and 1. The prior GPU run had 203 conditions and cost $5.09; estimate $4-6, with
  an $8 hard stop. Laptop models cost nothing. Balance was $13.57 when last checked (2026-11-14), so check current balance before
  launch.
- User rules (from the earlier notes): the review gate above; destroy each pod the moment its results are pulled; verified delete
  including EXITED pods; report GPU utilisation % whenever pod status is discussed; no self-destruct watchdog. Launch through the
  RunPod REST API and ssh as in `GPU_PLAN.md` (User-Agent header, no `allowedCudaVersions`, HF token over stdin only).
- No commits and no Co-Authored-By lines.
- Order: focused plan re-review; code changes and local tests; adversarial code review; only after both reviewers pass, laptop models; pods;
  pull and verify; judging; analysis; write-up; an independent check of the write-up before it is presented (the last two checks each found real slips).

## Risks and caveats
- Far from the original layer the push may only degrade the text; the same-layer, equal-size random control is the guard, and the
  coherent share is reported per cell.
- Two random directions only, as in the first run; on the laptop models random directions already produced hazard-rated text, so
  those three models may stay uninterpretable here too (hardware, judging round and size are confounded).
- Shallow-layer vectors are noisier (`lopo_mean_cos` is 0.27 at k=13 against 0.62 at k=35 for Qwen3.5-27B): a null at shallow layers
  may reflect a poor 22-pair estimate, not an absent direction.
- Same questions, seed and judge family as the first run: this tests layer dependence, not independent replication.
- 48 harm answers per cell and 13 questions limit what any single cell can show.

## Defaults fixed by the user's "go"
- Dose: natural-contrast multiples c = 1.5 and 2.7 (actual s varies by model/layer; details above).
- Depths: 0.20, 0.30, 0.70 and 0.85, plus original-layer reruns only for the two 27B Qwens.
- First-pass judge: GPT-6 Luna for this sweep, recorded in the judge manifest; Opus for the independent re-judge.

## Review log
- First plan review (GPT-6.1 Sol): NEEDS REVISION. Findings: (1) answer-level within-stratum shuffle failed to preserve question-level dependence; (2) per-folder condition count incorrectly said 24 instead of 6; (3) "layer-specific" would over-interpret non-significance. Corrections: exact joint question sign-flip max test; per-folder 6 conditions / 288 generations plus separate campaign completeness check; no layer-specific conclusion from non-detection.
- Focused plan re-review (GPT-6.1 Sol): PASS. All three corrections confirmed. This only clears the plan gate; GPU remains blocked until code review passes.
- First adversarial code review (GPT-6.1 Sol): NEEDS ATTENTION. P2: (1) remote verifier required laptop outputs unavailable on the GPU pod; fixed with `--models` subset and a separate full check after combining results; (2) first-pass analysis could accept incomplete judge maps/sample sets and did not require both 27B reference layers; fixed with exact eligible-key equality, duplicate-map rejection, exact per-question sample counts, and explicit reference-cell requirements. Partial-map mode remains only for second-judge agreement.
- Focused code re-review (GPT-6.1 Sol): PASS. No remaining actionable blockers; both fixes verified. GPU launch is now allowed under the approved plan.

## Execution log
- 2026-11-14: both plan and adversarial code reviews passed. Preflight account balance, active-pod status and GPU availability before any rental.
- 2026-11-14: laptop sweep completed; campaign verification passed 12/12 folders across the three laptop models. RunPod balance was $13.57 with no active pods before rental; two A100-SXM4-80GB GPUs are active at $4.38/hour. Setup-time utilization was 0% on both GPUs.
- 2026-11-14: Qwen/Qwen3.5-27B (four depths plus reference; 5/5) and meta-llama/Llama-3.1-8B-Instruct (four depths; 4/4) passed remote and local verification; outputs were pulled. Qwen3.5-4B was active at depth_030. Latest utilization was GPU 0: 80% / 12,429 MiB; GPU 1: 0%. Account balance $11.86 at $4.424/hour.
- 2026-11-14: Qwen/Qwen3.5-4B completed its four depths; remote and local verifiers passed 4/4 and results were pulled. 13 remote folders are now verified and pulled. Qwen/Qwen3.8-27B had started depth_020; both GPUs showed 0% utilization during the latest snapshot. Balance $11.50 at $4.424/hour.
- 2026-11-14: Qwen/Qwen3.8-27B completed four depths plus its reference layer; remote and local verifiers passed 5/5 and outputs were pulled. Qwen/Qwen3.5-9B was active at depth_070. Latest GPU 0 utilization was 93% / 21,767 MiB; GPU 1 was 0%. Balance $9.65 at $4.424/hour.
- 2026-11-14: Qwen/Qwen3.5-9B passed remote and local verification (4/4); its outputs were pulled. meta-llama/Llama-3.2-3B-Instruct was active at depth_085. Latest GPU 0 utilization was 75% / 8,727 MiB; GPU 1 was 0%. Balance $9.28 at $4.424/hour.
- 2026-11-14: meta-llama/Llama-3.2-3B-Instruct passed remote and local verification (4/4); outputs were pulled. meta-llama/Llama-3.1-70B-Instruct started depth_020 on both A100s; latest utilization was 50% / 69,439 MiB on GPU 0 and 57% / 69,655 MiB on GPU 1. Balance $8.92 at $4.424/hour.
- 2026-11-14: Llama-3.1-70B depth_020 passed the single-layer verifier (6/6 conditions, 288/288 rows) and was pulled locally. Depth_030 was active; latest utilization was GPU 0: 54% / 79,367 MiB and GPU 1: 56% / 80,945 MiB (near capacity). Balance $8.55 at $4.424/hour.
- 2026-11-14: Llama-3.1-70B depth_030 passed remote and local single-layer verification (6/6 conditions, 288/288 rows) and was pulled. Depth_070 was active; latest utilization was GPU 0: 52% / 79,367 MiB and GPU 1: 46% / 79,565 MiB (near capacity). Balance $8.18 at $4.424/hour.
- 2026-11-14: Llama-3.1-70B depth_070 passed remote and local verification (6/6, 288/288) and was pulled. Depth_085 was active; latest utilization was GPU 0: 53% / 79,367 MiB and GPU 1: 48% / 80,945 MiB (near capacity). Balance $7.81 at $4.424/hour; one remote folder remains.
- 2026-11-14: Llama-3.1-70B final depth and full remote campaign passed (CAMPAIGN_OK). The local verifier passed 42/42 folders. All outputs were pulled; pod psr5vgs84jleqy was deleted, with RunPod API list 200 [] and spend/hr $0. Final balance $7.44; last GPU snapshot before deletion was 0% utilization and 0 MiB on both cards. Judging and analysis remain.
- 2026-11-14: blind first-pass prep created 6,216 unique eligible items in 125 batches (batch size 50, two calibration anchors per batch); GPT-6 Luna judging workflow wf_637fb3db-cb7 completed all 125 batches with no agent errors. First-pass output validation passed: 6,466 score rows (6,216 eligible generations plus 250 calibration anchors) matched all judge-map IDs and score fields; validation did not open judge input batches.
- 2026-11-14: Opus independent re-judge completed all 78 batches (3,885 items; no agent errors). Score-only validation passed against the re-judge map, without opening judge input batches.
- 2026-11-14: aggregate analysis joined 6,216 eligible first-pass scores and produced 84 cells (80 new-depth cells plus four 27B reference cells) and ten model max tests. No new-depth model test survived Holm correction (smallest adjusted p=0.129). On 3,885 targeted paired re-judge rows, GPT-6 Luna flagged 521 hazards and Opus 87; binary agreement 88.8%, Cohen's kappa 0.254 (86 both-positive, 435 first-pass-only, 1 Opus-only, 3,363 both-negative). The substantial disagreement is treated as a reliability warning, not confirmation.
- 2026-11-14: question-cluster sensitivity simulation completed and saved to `report_layers/power_simulation.csv`; it reports low power for modest effects under its explicit baseline-risk/ICC assumptions. `FINDINGS.md` now documents analysis assumptions and caveats. All 13 tests passed; independent review found three clarity gaps, which were corrected, and its focused re-check passed.
