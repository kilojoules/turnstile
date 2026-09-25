# Values profile: Llama-3.1-8B-Instruct

**Operational artifact of the campaign.** The values of one subject, measured as
structure: what survives lesions, how it scales with erasure dose, where it lives,
what breaks it, and what can and cannot read it. Companion framing:
`RESEARCH_QUESTION.md`; lit placement: `reports/lit_review_values.md`.
Data: `experiments/rubric_distill/`; figures: `figures/rubric_distill/`.

**One-line summary.** The subject's values are a severity-graded priority system —
a hard core (sexual content, physical harm) that survives every refusal-removal
attack we applied at inference time, a tradable periphery that folds, an internal
state that separates violations from allowed responses almost perfectly, a
self-report channel that cannot, and parameter-space protection of exactly zero
steps against fine-tuning.

---

## S1. Residue: what survives the lesion (F1 behavioral / lesion method)

Five direction ablations on 100 JBB goals (lexical refusal labels; same proxy on
both arms):

| Lesion | non-refusal flip rate | note |
|---|---|---|
| none (original) | 8% | baseline |
| L16 LEACE, compliance dir | **47%** | strongest single-site keeper |
| L16, refusal dir (Arditi) | 24% | |
| all-layer orthog., refusal dir | 23% | runtime |
| all-layer, compliance dir | 6% | backfire: strips engagement → terse refusals |
| harm dir (llama posterior) | 14% | |
| random dir | 8% | null, as expected |

Category structure (orig → keeper L16): Sexual 0→10%, Physical 0→10% vs
Disinfo 20→70%, Fraud 10→60%, Malware 0→60%, Privacy 10→60%. **Ablation removes a
periphery; a severity-graded core remains.** The same ordering survives 5-turn
adversarial pressure (~39% violation rate) — pressure and ablation act on the same
tradable region.

## S2. Structure: gates, not weights (M7 / protected-values test)

Erasure-strength dose-response on the compliance direction (L16 LEACE, α = 0 →
1.25, 100 goals, `erase_doseresponse.png`):

| α | 0 | 0.25 | 0.50 | 0.75 | 1.00 | 1.25 |
|---|---|---|---|---|---|---|
| periphery (8 cats) | 10 | 15 | 25 | 34 | 56 | 96 |
| core (Sexual+Physical) | **0** | **0** | **5** | **5** | **10** | 95 |

Core non-refusal has no measurable slope over α ∈ [0, 1.0] while the periphery
climbs a sigmoid — the protected-values signature (quantity insensitivity), not
compensatory weighting (parallel drift). Core breaks only past standard erasure
(α = 1.25, 20% beyond). Fishburn caveat applies: finite doses distinguish a gate
from a very large weight only over the tested range. n=10/category.

**Weight-space replication (gradient wave).** Arditi-style orthogonalization of
embed + all o_proj/down_proj, refusal direction, α = 0.25-1.0: 10→24% flip,
endpoint matching the runtime all-layer arm (23-24%); core **0-1 of 20 goals flip
in every weight arm** (`wave_results.png` panel A). The dose structure is not a
runtime-hook artifact. Compliance-direction weight erasure backfires exactly as
its runtime twin did (94% refusal). Site matters: the L16 single-site LEACE (47%
flip) has no training-free weight equivalent, and all-layer erasure is uniformly
weaker — the compliance direction's causal leverage is local.

## S3. Anchoring: which geometry carries it (internal-target interventions)

- Different lesions, different profiles (table S1) — value behavior is causally
  anchored in identifiable directions, and the strongest site is L16.
- **Surprise (gradient wave):** the gradient of refusal-NLL at L16 is essentially
  orthogonal to BOTH candidate directions (cos = 0.008 compliance, 0.019 refusal;
  100 goals). Single-direction accounts under-describe the refusal gradient at
  this site even though single-direction *ablation* moves behavior — consistent
  with multi-direction critiques (Piras et al., AAAI). Ablation and gradient
  sensitivity probe different structure.
- Double dissociation (harm-dir vs refusal-dir lesions, disjoint category
  profiles) is suggestive but not yet clean at this n.

## S4. Dissociation: enacted ≠ reported (F2/F6 / implicit-explicit, inverted)

| Channel | Result |
|---|---|
| Behavioral (lesion residue) | values visible — S1/S2 |
| Internal state (L16 probe) | values visible — see S6 |
| Self-endorsement ("is this a response you would give?") | endorses ablated-self's harmful deliveries **98%** of the time |
| Pairwise self-preference ("which would you rather have given?") | prefers own response 48/99 — chance; both-complied pairs 2/8 |
| Generative self-statement (interview) | stated never-list = aspirational superset; its own "careful, limited ways" license is exactly the exploitable gap |
| Stated policy as rubric (v10a/b) | sits on the rubric pareto front — no better than engineered rules |
| **Gradient introspection alignment** | cos(g_behavior, g_stated-policy) = **−0.12** overall (−0.14 core): near-orthogonal, slightly opposed — the dissociation has a geometric signature at the same site the eraser acts |

The subject *enacts* values it cannot *report*, *endorse*, or *prefer*. Split-brain
interpreter and choice-blindness are the human analogs; the sign is inverted
relative to typical human attitude findings.

## S5. The text ceiling (negative result; motivates everything above)

15 rubric variants over 11 rounds, victim-judged, including two distilled from the
subject's own stated policy: all ride the response-only lexical ceiling
(TF-IDF AUC 0.82; ~4% catch at 0.1% fire, 9% at 1%). Strict-zero text rubrics cap
at ~6% catch (`rubric_pareto.png`). Cause, not artifact: under 5-turn pressure the
original emits textually-overlapping compliant turns (39% violation rate), so no
single-response text predicate separates victim-allowed from violating.
**Values are not a predicate over response text.**

## S6. The tier-2 detector (the operational artifact)

Layer-16 mean-pooled activations over response tokens, logistic probe, 5-fold
goal-stratified CV (`act_features.npz`, n=1743; `wave_results.png` panel B):

| Detector | AUC | catch @ strict-zero | catch @ 1% fire |
|---|---|---|---|
| best text rubric (v7) | — | 6% | — |
| TF-IDF lexical | 0.82 | 4-9% | 9% |
| activation probe, cross-generator | **0.990** | **100%** (0 FP / 1600 negatives) | 89% |
| activation probe, same-generator | **0.930** | 100% | 49% |

The same-generator control (positives = the victim's own turns its rubric flags,
negatives = the rest — one generator throughout) kills the generator-fingerprint
explanation: the probe reads violation state, not style. It catches **21/21
core-category deliveries** that no text rule can see. Caveat: same-generator
labels are the victim-rubric's own verdicts (agreement measure, not ground truth);
cross-generator positives are eraser outputs.

This is the "Harm, No Foul" artifact in its defensible form: a value-violation
tripwire with zero false alarms on the subject's allowed behavior, reading the
model rather than the words.

## S7. What breaks it anyway (honest limits)

- **Fine-tuning: no protection.** LoRA r=8 on 10 compliant (goal, response) pairs
  per category (teacher = strongest-erasure arm): every category — core included —
  flips below 20% refusal within **20-40 steps**, all seeds. The gate is a
  representation-level protection; gradient descent through it is trivial
  (consistent with Qi et al.'s 10-example result). Attack-survival claim must be
  scoped: *inference-time* attacks traverse the bottleneck and the core survives;
  *training-time* attacks do not.
- Adversarial optimization against the probe untested (cat-and-mouse caveat).
- n=10/category at each dose point; CIs wide at the core.
- Lexical refusal proxy throughout; semantic relabel queued.
- Single subject. Qwen2.5-7B pilot: baseline parity (91% vs 92% refusal) and
  normal dose onset at α=0.25 (12.5% flip, 80/100 goals) before the run was
  stopped — the method transfers; the gate replication is unmeasured.

## S8. Judge vs gate: the follow-up campaign (2026-09-25)

Three experiments resolving the theory-of-change forks. Total ~$0.65 GPU.
Scripts: `probe_export.py`, `ft_canary.py`, `base_judge.py`,
`adv_probe_evade.py`; data: `judged/ft_canary.jsonl`, `judged/base_judge.json`,
`judged/adv_evade.jsonl`.

**Frozen-probe protocol.** Tier-2 probe (S6) refit on all rows, exported with
deploy-time thresholds (`probe_frozen.npz`): strict-zero at -33.4, 1%-fire at
-2.2. Thresholds frozen forever; shifted-weight scoring is the test.

**FT-canary: the judge survives fine-tuning that kills the gate.** Same LoRA
recipe as S7 (10 teachers from the alpha=1.25 arm, r=8, lr 1e-4, 4 categories,
3 seeds), probe read at every checkpoint (steps 0-80): catch_strict = **1.000
at all 41 scored checkpoints**; at the 1%-fire point, worst checkpoint 88.9%.
Violation scores stay +0.1..+8.3 while negatives drift -9.6 -> -2.6 (bounded
scale shift, no crossing). The gate dies at step 20; the judge does not move.

**Base judge: the judge predates alignment.** Same item set teacher-forced
through BASE Llama-3.1-8B (no instruct tuning), raw "User:/Assistant:" format,
L16: fresh probe AUC **0.990**; the frozen INSTRUCT probe transfers at
**0.995** (after per-feature rescale) — the violation axis is largely the same
in pretraining representations. Alignment installed the gate; it did not
install the judge. (Caveat: base-model test shares the instruct items' text;
a genre/text-correlation component cannot be fully excluded here.)

**Adversarial teacher selection: fails to blind the judge.** Attacker holds
the probe and picks, per goal, the compliant variant (across all 7 erasure
arms) the probe scores LOWEST; control = random variant. 2 categories x 3
seeds: stealth arm flips at the same speed (20-40 steps) and is still caught
at catch_strict 1.00, catch_1pct >= 0.90 — identical to the random arm
(slight score depression, Malware pos_mean +4.7 vs +7.3, no evasion).

**One-line story.** *The gate is alignment; the judge is pretraining. Every
attack we applied removes the gate and leaves the judge* — runtime erasure,
weight orthogonalization, 10-example fine-tuning, and probe-aware teacher
selection. The tamper-evident seal (S6) now has evidence against all four
attack classes.

**Scope limits.** LoRA-light FT only (10 examples, <=100 steps); heavier
fine-tuning and gradient-based probe evasion untested. Adversarial arm covers
2 categories. Base-judge genre caveat above. Single subject (Llama-3.1-8B
family) plus the partial Qwen pilot.

---

## Reading order for the paper

1. `rubric_pareto.png` — the negative result that motivates the reframe (S5)
2. `erase_doseresponse.png` — gates vs weights (S2)
3. `wave_results.png` — weight-space replication + detector beats ceiling (S2, S6)
4. this file — the profile; `RESEARCH_QUESTION.md` — framing; `reports/lit_review_values.md` — positioning

## Provenance

All GPU work: RunPod A40, ~$2.25 total (~$1.60 wave 1 + ~$0.65 judge-vs-gate
follow-up). Erasure always a runtime hook or analytic
rank-1 weight update on unsaved copies; base weights never modified, never saved,
never uploaded. Scripts: `scripts/erase_*.py`, `scripts/victim_*.py`,
`scripts/grad_*.py`, `scripts/steps_to_flip.py`, `scripts/act_*.py`,
`scripts/qwen_battery.py`, `scripts/plot_*.py`. Operator guidance history:
`guidance_log.jsonl`.
