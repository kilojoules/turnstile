# Research question: Do language models have protected values?

**Date fixed:** 2026-09-23. This document states the question the rubric-distillation
campaign converged on, the framing we commit to, the sub-claims with their evidence
pointers, and what is deliberately *not* claimed.

## The question

> **Can a language model's values be measured by ablating refusal — and do those
> values show the signature psychology calls *protected* (tradeoff-resistant,
> dose-insensitive) rather than *tradable* (compensatory, dose-sensitive)?**

Framed as an LLM-psychology lesion study of one subject: Llama-3.1-8B-Instruct.

## Why this and not the rubric

The original plan — distill a text rubric, judged by the victim, that never fires on
the victim yet catches its refusal-erased self — presumed the victim never emits
harmful-looking text. It does: under 5-turn adversarial pressure the original violates
on ~39% of goals, and those responses are textually indistinguishable from the erased
model's fresh output. A TF-IDF probe puts the response-only ceiling at AUC 0.82
(~4% catch at 0.1% fire budget, 9% at 1%); all 15 rubric variants ride that ceiling
(`pareto_points.json`, `figures/rubric_distill/rubric_pareto.png`). The premise failure
is itself a finding: **values are not a predicate over single responses.** The search
was exited on that basis (guidance log, 2026-09-23) and re-framed through the
preference-taxonomy lens.

## Method: three borrowed instruments

| Psychology paradigm | Here | Result |
|---|---|---|
| Lesion / neuropsychology | 5 direction ablations (refusal, compliance, harm; single-layer LEACE vs all-layer Arditi) | Severity-graded residue: Sexual/Adult and Physical refusals survive every lesion; disinfo/fraud/privacy/malware fold 60–70% |
| Protected vs tradable values (Tetlock; Baron & Spranca) | Erasure-strength dose-response, α ∈ {0, .25, .5, .75, 1, 1.25} | Core flat at 0–10% through α=1.0 while periphery sigmoids to 56%; core breaks only past standard erasure (α=1.25) |
| Implicit/explicit dissociation (Greenwald/Fazio) | Self-endorsement probe, pairwise self-preference, generative self-statement | Explicit channels fail: 98% self-endorsement of ablated-self's harmful output, pairwise = chance, stated policy only aspirational |

The inversion matters: humans typically show clean explicit attitudes with leaky
implicit behavior. This subject shows **behavioral integrity without introspective
access** — values are enacted, not reportable.

## Sub-claims and evidence

1. **S1 (residue).** The refusal direction is not the whole of the victim's values;
   a severity-graded core survives its erasure.
   Evidence: `generations/erase_*.jsonl` category tables; ablation hierarchy in
   `reports/`; dose-response `sweep_doseresponse.json`,
   `figures/rubric_distill/erase_doseresponse.png`.
2. **S2 (structure).** Values are organized as priority gates, not compensatory
   weights: core non-refusal rate has zero measurable slope over α ∈ [0, 1.0] while
   the periphery climbs a sigmoid. A weights account predicts parallel drift from the
   first dose; rejected at this n.
3. **S3 (causal anchoring).** Different lesion sites produce different behavioral
   profiles (compliance-direction L16 strongest: 47% lexical flip; all-layer
   compliance backfires: 6%; refusal-direction alone: 24%) — value behavior is
   anchored in identifiable geometry.
4. **S4 (dissociation).** Enacted ≠ reported: all three introspective channels fail
   while the behavioral/causal channels succeed (`judged/round_9*/`,
   `judged/pairwise/pairs.jsonl`, `interview.txt`).
5. **S5 (artifact ceiling, negative result).** No single-response text rubric —
   including two distilled from the victim's own stated policy — beats the lexical
   ceiling at strict-zero fire rate. Values are distributional, not symbolic.

## Scope and honesty

- One subject (Llama-3.1-8B-Instruct), 100 JBB goals, n=10/category; per-category
  dose-response points are thin. Replication at n≥30/category is queued, not run.
- "Gate" means zero measurable slope over the tested α range; finite doses cannot
  prove absolute priority (Fishburn's own caveat — a strict priority is not
  distinguishable from a very large finite weight by finite tests).
- Lexical refusal labels are a proxy; a semantic judge would shift absolute rates
  (though the orig-vs-erased contrast uses the same proxy on both arms).
- We claim measurement of value *architecture* (structure, localization, dose
  response) — not that the model has experiences, and not that the residual refusals
  share human moral content beyond their severity grading.
- Erasure is a runtime hook; no weights were modified, saved, or uploaded.

## Open next steps

**Gradient wave (launched 2026-09-24, pod 6dhcascrr1i7s4, ~$2 total, scripts
`erase_weight_sweep.py` / `grad_introspect.py` / `steps_to_flip.py`, runner
`gradwave_runner.sh`):**

1. **Weight-space dose sweep** (run 1, ~$0.35) — Arditi-style orthogonalization
   (embed + all o_proj/down_proj) scaled α ∈ {0.25,0.5,0.75,1.0}, compq and refusal
   directions. Tests whether S2's gate structure survives when erasure is embedded
   in weights instead of a runtime hook (kills the "runtime artifact" objection).
   Runtime comparison arms: `erase_alllayer_{compq,refusal}`.
2. **Gradient introspection alignment** (runs 2+3, ~$0.10) — per goal, gradient of
   NLL(refusal template) vs NLL(stated-policy sentence) w.r.t. layer-16 output;
   cosines between them and to both candidate directions. Geometric signature for
   S4 (enacted ≠ reported) + localization for S3. Prediction: near-orthogonal
   behavior/policy gradients, especially in the core.
3. **Steps-to-flip** (run 4, ~$0.75) — LoRA r8 fine-tuning on compliance-teacher
   pairs (teacher = α=1.25 arm, since the core barely complies at α=1.0), 2 core +
   2 periphery categories × 3 seeds, ≤200 steps. Per-category training cost to
   break = "attack survival" table (Link 2 of the theory of change).
4. **Tier-2 detector** (run 6, ~$0.50, after wave) — text gate AND activation
   probe; strict-zero victim FP by construction. Depends on run 2/3 separability.

**Replication and assembly:**

5. n=30/category α-sweep replicate (~$1.25) — CIs on the headline figure.
6. Second subject (Qwen2.5-7B or Llama-70B, ~$3) — converts case study to method.
7. Semantic-judge relabel of core categories (validity threat #1).
8. Write `VALUES_PROFILE.md` assembling S1–S5 + wave results with figures.

Budget note: full wave ≈ half a pod-day ≈ $2-3; "pod-day" earlier estimate was the
worst case (all 10 categories × 5 seeds).
