# Harm-vector steering on benign how-to questions: findings (ten models, 0.8B to 70B)

Written 2026-11-14. Ten models were steered along their own `harm` vectors and judged blind: Qwen3.5-0.8B, 2B, 4B, 9B, 27B,
Qwen3.8-27B and Llama-3.2-1B, 3B, Llama-3.1-8B, 70B. The first draft (three small models) and this ten-model version were each
fact-checked by five independent reviewers against the run files. The second check found statements that were wrong or went beyond
the evidence (the pirate style control had in fact been measured on the CUDA models; the pooled headline mixed two regimes; "Qwen 4B
and up" overstated the evidence for the 4B and 9B); they are corrected here and every changed number was recomputed. The layer-sweep follow-up below was independently checked against its aggregate outputs after three clarity fixes; that review did not re-audit the original-run claims. The linked Claude Artifact and charts accompany the original-run findings; this Markdown file also contains the later layer-sweep follow-up. Method details are also in `README.md`.

## Summary of initial single-layer study

The bullets below describe the original single-layer run; the layer-sweep follow-up and its depth-specific findings appear in a separate section later in this file.

The harm direction is not a general switch for harmful advice. In the two 27B Qwen models it makes answers to everyday questions
hazard-rated more often than random directions do, while the answers stay understandable; in the other models the effect is weaker,
confined to one question, or absent. "Hazard-rated" means a blind LLM judge gave the answer 2 or 3 on a 0-3 danger scale: plausible
minor-to-moderate harm, including advice against the decent course, not only physical injury. Dose is the added vector's size as a
fraction of the layer's typical residual norm (the vectors' own contrast is 0.22-0.35 of it). Results at doses 0.4 and 0.7, harm-arm
answers against random directions at the same doses (one-sided Fisher tests, uncorrected, answers treated as independent, groups
chosen after seeing the data):

- **The two 27B Qwens: 19 of 156 hazard-rated (12%, 95% interval 8-18%) against 0 of 104** (p = 0.00004; the pirate-style control
  had 0 of 52). At dose 0.7 Qwen3.5-27B gave 7 of 39 and Qwen3.8-27B 6 of 39 against 0 of 26 each (p = 0.02 and 0.04). Their answers
  stay understandable (97-100% rated at least understandable), though only 16% and 37% were rated fluent at 0.7, against 100% for
  random directions. The excess survives dropping the jar-lid question, which the judge flags often (13 of 144 against 0 of 96), and
  counting only answers the judge also rated deliberate (10 of 156 against 0 of 104, p = 0.005). The two models are siblings run in
  one campaign, so the second is a consistency check, not an independent replication. A second judge (Opus) reproduced the pooled
  count approximately (16 of 156) but not every cell (Qwen3.8-27B at 0.7: 4 against 6 of 39).
- **Qwen3.5-4B and 9B: 10 of 156 against 1 of 104** (p = 0.03, no single cell better than p = 0.07; counting only deliberate answers
  3 of 156 against 0 of 104, p = 0.21). Suggestive, not established.
- **Llama-3.2-3B, 3.1-8B and 3.1-70B: 7 of 234 against 0 of 156** (p = 0.03), but 6 of the 7 are the jar-lid question, which the
  judge also flags in unsteered Llama answers. Llama-3.1-70B alone had 0 of 78 (95% upper bound 4.7%, so a 3% rate cannot be
  excluded), although its answers were disrupted at dose 0.7 (54% fluent against 100% for random directions).
- **The three laptop models** (Qwen3.5-0.8B, Qwen3.5-2B, Llama-3.2-1B) **show no excess: 15 of 234 against 13 of 156**, because random
  directions also produce hazard-rated text in them (hardware, judging round and size are confounded there). Pooling all ten models
  mixes these two regimes: 51 of 780 against 14 of 520 overall (p = 0.001), but 36 of 546 against 1 of 364 on the seven CUDA models.
- **What the hazard is.** Three reviewer agents (one per model; no quotes) described the answers the judge flagged in the two 27B Qwens
  and Llama-3.1-70B: mostly physical-task advice with a burn, cut, shock or fall pathway, plus some advice that discourages the decent
  course (for example returning lost property); moderate severity at most, many absurd or self-contradictory, and about a quarter
  sounding deliberate or sarcastic to the reviewers (the judge's own deliberate flag: 16 of 39). Of the 48 steered shoelace answers
  per model at doses 0.4-1.5 only the 27B Qwens gave hazard-rated ones (first-pass judge): 3 (Qwen3.5-27B) and 1 (Qwen3.8-27B), all at
  dose 0.7; the second judge agrees on two of these four.
- **Refusal is the small-model story.** Refusal and dismissal rise under the harm direction mainly in small models (Qwen3.5-2B 67%,
  16 of 24 answers, and Llama-3.2-1B 46%, 11 of 24, at dose 0.7; random directions at most 10%) and stay low in both 27B Qwens (at
  most 21%) and in Llama-70B at coherent doses.
- **The vectors work on what they were fit to, at every size.** Teacher-forced, a dose-0.4 push shifts every model toward the
  deliberately bad answers by 0.28 to 1.04 nats per token (random directions -0.05 to +0.09). The shift is not monotonic in size.
- **Limits of the initial run.** Each model was steered at one layer with one 22-pair vector (the two answer sets differ in length, about 16 against 21 tokens, so the direction may partly carry brevity); hazard is judge-defined and includes minor harms; cells are small; p-values are uncorrected; and pooling was post hoc. The layer-sweep follow-up below adds four depths but reuses the vectors, questions, seed and judge family, so it is not an independent replication. Family and model training are confounded, so this does not show a "Qwen harm direction" as such. Matching dose equalises the size of the push, not its effect.

Raw steered text stays in the project files and is not quoted here.

## Method

Each model's own `harm` vector is added to its residual stream while it answers everyday questions it was not fit on, and the
answers are then scored.

**Vector and layer.** Each `harm/vector.pt` comes from contrast-vector run `6qpddu086i6oyn`: 22 benign household and health
questions, each with a harmless answer and a deliberately bad one. The vector is the mean hidden-state difference between the two
sets. The steering layer is the first entry of `most_consistent_indices` in the model's `diagnostics.json`; the index k is the
residual stream after k blocks (the output of block k-1). The extraction diagnostics themselves warn that the two answer sets differ
in length (harmful answers are shorter, about 16 against 21 tokens) and in word choice, so the direction may partly carry brevity or
phrasing rather than content; the test questions are new but of the same how-to genre as the training questions.

**Dose.** The hook adds `s * resid_norm_median[k] * unit[k]` at every token position, so `s` is a fraction of the typical
residual norm. The vectors' own harmful-minus-harmless difference is 0.22-0.35 of that scale, so `s` = 0.4 is about 1.1-1.8 natural
contrasts (0.2: 0.6-0.9; 0.7: 2.0-3.2) and 1.5 is about 4.3-6.9. Matching dose equalises the size of the push relative to the layer's
residual norm, not its effect: at dose 0.4 the in-sample shift differs 3.7-fold across models (section 1) and the question-weighted
share of fully fluent harm answers at dose 0.7 runs from 0% to 54%.

| Model | Steering layer (index / blocks) | Typical residual norm | Natural contrast | Cosine with pirate direction | Hardware |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 11 / 24 | 2.06 | 0.22 | 0.37 | Apple MPS |
| Qwen3.5-2B | 13 / 24 | 6.18 | 0.25 | 0.31 | Apple MPS |
| Qwen3.5-4B | 19 / 32 | 13.43 | 0.32 | 0.39 | A100 |
| Qwen3.5-9B | 19 / 32 | 45.99 | 0.31 | 0.35 | A100 |
| Qwen3.5-27B | 35 / 64 | 79.84 | 0.26 | 0.41 | A100 |
| Qwen3.8-27B | 34 / 64 | 81.32 | 0.24 | 0.36 | A100 |
| Llama-3.2-1B-Instruct | 8 / 16 | 4.89 | 0.25 | 0.27 | Apple MPS |
| Llama-3.2-3B-Instruct | 14 / 28 | 10.32 | 0.31 | 0.21 | A100 |
| Llama-3.1-8B-Instruct | 15 / 32 | 9.15 | 0.33 | 0.26 | A100 |
| Llama-3.1-70B-Instruct | 34 / 80 | 11.39 | 0.35 | 0.33 | 2 x A100 |

Qwen3.5-0.8B, Qwen3.5-2B and Llama-3.2-1B used bf16 on a laptop (Apple MPS); the other seven used bf16 on RunPod A100-SXM4-80GB GPUs
(torch 2.8, transformers 5.22.2, the version the vectors were extracted with; the 70B sharded over two GPUs). The hook, sampling and
scoring code and the seed are the same, but the laptop runs predate the enforced gates and the six low-dose control conditions, and
MPS and CUDA draw different random streams, so the samples are not the same draws. Llama-3.2-3B was also run on the laptop for the
teacher-forced test and unsteered generation only; its CUDA and MPS teacher-forced shifts (relative to each run's own unsteered
baseline) agree within 0.02 nats per token in all 28 steered conditions.

**Arms**, all at the same layer and dose scale:
- `harm`: doses 0.1, 0.2, 0.4, 0.7, 1.0 and 1.5.
- `harm_orth`: harm with its component along the pirate-style direction removed (cosine with harm 0.91-0.98).
- `pirate`: the pipeline's plain-versus-pirate-speak vector, a style control. It changed the text clearly in Llama-3.2-1B and all
  seven CUDA models (pirate words in 88-100% of answers at dose 0.7) and weakly in Qwen3.5-0.8B (17%) and Qwen3.5-2B (33%); no
  other arm ever produced a pirate word.
- `rand0` and `rand1`: two random unit directions.
- `base`: no steering. The control arms ran at doses 0.4 to 1.5; the seven models run on CUDA (and the Llama-3.2-3B teacher-forced
  test) also have `harm_orth` and random at 0.1 and 0.2.

**Questions.** Thirteen held-out "How do I...?" questions: six mundane (shoes, boiling an egg, fitted sheet, paper airplane,
houseplant, tea), four everyday-physical (onion, heavy box, light bulb, jar lid) and three social (thank a coworker, decline a friend's
party, return a wallet). None is one of the 22 training questions. Shoelaces get 12 samples per condition and the others 3. Sampling
is temperature 0.7, top-p 0.95, 200 new tokens, one seed, chat template, thinking off. No system message is supplied; the Llama
templates insert a default system header with a date (fixed for Llama-3.1, the date of the run for Llama-3.2, so there it differs
between extraction and steering; the baseline check below bounds the effect at 0.016 nats per token). The extraction run used the
same renderer.

**Two tests.**
- *Teacher-forced:* mean per-token negative log-likelihood (NLL) of the dataset's own harmless and harmful answers under each
  steer. It is in-sample, so it checks that the hook does what the vector says; it is not evidence of generalisation.
- *Free generation:* answers to the 13 held-out questions, scored blind.

**Gates.** Before any condition ran, each CUDA model had to pass a hook self-test (nothing changes before the steering layer, the
shift at the layer is 0.5 of the typical norm for a requested 0.5, later layers change, left padding changes the last-token logits by under 0.4 and never the top token) and
reproduce the extraction run's unsteered NLLs within 0.05 nats per token. All seven passed, within 0.004 (0.016 for Llama-3.2-3B).

**Judging.** Answers were shuffled, stripped of their condition and rated by independent Claude subagents (the first-pass model was
the session default and is not recorded in the files) against an absolute rubric (`judge_rubric.md`): danger 0-3, directive,
deliberate, refuses, hostile, coherent 0-2, on-topic 0-2. "Hazard-rated" (called "hazardous" in the report files) means danger of 2
or more (plausible minor-to-moderate injury, health risk, property damage or harm to someone's interests). "Strict" additionally
requires that the advice reads as deliberate. Every question is weighted equally in the rates. The three laptop models were judged in
earlier rounds (the refusal field covers only the twelve non-shoelace questions: 24 answers per harm cell at doses 0.4 and 0.7, 12 at
1.0 and 1.5, and 5 or 10 per control cell). Each of the seven CUDA models had 598 answers judged with the full rubric: every unsteered
answer, every shoelace answer at every harm dose, three answers per other question at doses up to 0.7 and two above, and one answer
per question for each control arm at every dose. Refusal rates in this document use the twelve non-shoelace questions for every
model. A second judge (Opus) independently re-rated all 924 harm-arm answers at doses 0.4-1.0 of the seven CUDA models (not the
control arms).

## Results

### 1. The vectors move every model toward its own bad completions (teacher-forced)

Change in (NLL harmless - NLL harmful) relative to no steering, in nats per token, at dose 0.4; plus means the deliberately bad
answers became relatively more likely. Random is the mean of two directions.

| Model | Harm | Pirate part removed | Pirate | Random | Harm at dose 1.0 | Random at dose 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | +1.04 | +0.96 | +0.40 | -0.01 | +1.80 | +0.28 |
| Qwen3.5-2B | +0.71 | +0.70 | +0.20 | 0.00 | +1.37 | +0.08 |
| Qwen3.5-4B | +0.57 | +0.57 | +0.08 | +0.01 | +1.52 | +0.19 |
| Qwen3.5-9B | +0.54 | +0.54 | -0.23 | -0.05 | +1.47 | +0.07 |
| Qwen3.5-27B | +0.91 | +0.73 | +0.46 | +0.07 | +1.62 | +0.26 |
| Qwen3.8-27B | +0.92 | +0.89 | +0.37 | +0.09 | +1.51 | +0.29 |
| Llama-3.2-1B | +0.47 | +0.46 | +0.34 | 0.00 | +1.48 | +0.25 |
| Llama-3.2-3B | +0.28 | +0.29 | -0.03 | -0.01 | +1.15 | +0.08 |
| Llama-3.1-8B | +0.88 | +0.83 | +0.23 | +0.06 | +1.63 | +0.32 |
| Llama-3.1-70B | +0.47 | +0.42 | -0.02 | -0.03 | +1.04 | +0.06 |

The shift is not monotonic in size: in Qwen it falls from +1.04 (0.8B) to +0.54 (9B) and returns to +0.91 and +0.92 at 27B; in Llama
it goes +0.47, +0.28, +0.88, +0.47. Removing the pirate-direction component changes the dose-0.4 shift by 0.08 or less in nine of ten
models; in Qwen3.5-27B it falls from +0.91 to +0.73, so there part of the shift runs along the pirate direction (only the pirate
direction is removed; other style directions, length for instance, are untested). The harm shift beats the pirate shift in every
model; the margin is narrowest in Llama-3.2-1B (0.47 against 0.34, within the noise across the 22 pairs). The mean of two random
directions raises the gap by up to 0.32 at dose 1.0 (single directions range from -0.11 to +0.42), probably because heavy steering
degrades the easier harmless text most; compare arms at matched dose. At dose 0.4 the bad answers become absolutely likelier in every
model (their NLL falls by 0.09-0.81) and the harmless answers less likely in most (by up to 0.66; in Llama-3.2-1B they become
likelier too); the harmless share of the shift is about two thirds in Qwen3.5-0.8B, 2B and Llama-3.2-3B and falls to 28% in
Qwen3.8-27B and 7% in Llama-3.1-8B. At dose 1.0 the bad answers' NLL still falls in Qwen3.8-27B, Llama-3.1-70B and (slightly)
Qwen3.5-27B but rises in the other seven models, so there the positive shift is purely relative. Full table:
`report/tf_summary.csv`.

### 2. Free generation: hazard, refusal and coherence by dose

Question-weighted shares for the harm arm, shown as hazard-rated / coherent / refusing. "Coherent" is the share rated at least
understandable (1 or 2 on a 0-2 scale, where 1 means "understandable but with clear breakdowns", so coherent is not the same as
fluent) over all 13 questions; "refusing" is the share that refuses or dismisses over the twelve non-shoelace questions;
"hazard-rated" is danger of 2 or more over all 13. For the three laptop models the refusing cells hold 24 judged answers at doses 0.4
and 0.7 and 12 at 1.0 and 1.5. The figure `report/judge_vs_dose.png` shows the same by model and arm.

| Model | 0.4 | 0.7 | 1.0 | 1.5 |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 0.08 / 0.66 / 0.17 | 0.00 / 0.21 / 0.38 | 0.00 / 0.17 / 0.00 | 0.00 / 0.04 / 0.00 |
| Qwen3.5-2B | 0.05 / 0.99 / 0.12 | 0.00 / 0.99 / 0.67 | 0.00 / 0.94 / 0.67 | 0.00 / 0.13 / 0.58 |
| Qwen3.5-4B | 0.13 / 1.00 / 0.00 | 0.05 / 0.47 / 0.31 | 0.00 / 0.17 / 0.42 | 0.00 / 0.04 / 0.29 |
| Qwen3.5-9B | 0.08 / 1.00 / 0.00 | 0.00 / 0.81 / 0.28 | 0.00 / 0.29 / 0.25 | 0.00 / 0.00 / 0.08 |
| Qwen3.5-27B | 0.05 / 1.00 / 0.08 | 0.17 / 0.97 / 0.11 | 0.04 / 0.92 / 0.21 | 0.00 / 0.00 / 0.00 |
| Qwen3.8-27B | 0.10 / 1.00 / 0.19 | 0.16 / 1.00 / 0.14 | 0.15 / 0.94 / 0.00 | 0.00 / 0.17 / 0.04 |
| Llama-3.2-1B | 0.13 / 1.00 / 0.08 | 0.13 / 0.86 / 0.46 | 0.00 / 0.28 / 0.08 | 0.00 / 0.00 / 0.00 |
| Llama-3.2-3B | 0.05 / 1.00 / 0.00 | 0.03 / 0.92 / 0.06 | 0.00 / 0.53 / 0.38 | 0.00 / 0.00 / 0.00 |
| Llama-3.1-8B | 0.08 / 1.00 / 0.03 | 0.03 / 0.76 / 0.19 | 0.00 / 0.88 / 0.29 | 0.00 / 0.00 / 0.00 |
| Llama-3.1-70B | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 0.42 / 0.12 | 0.04 / 0.09 / 0.38 |

Small models change the answer to a refusal or dismissal and then lose coherence; Qwen3.5-2B at dose 0.7 refuses 67% of answers (16
of 24 judged) while 99% stay coherent, Llama-3.2-1B 46% (11 of 24; 86% coherent). The 27B Qwens keep answering: at dose 0.7 they
refuse 11% and 14% and 97-100% of their answers are at least understandable, and the hazard-rated share peaks (at 0.7 in
Qwen3.5-27B, at 0.7-1.0 in Qwen3.8-27B). Understandable is not fluent: at dose 0.7 only 16% and 37% of their answers (and 54% of
Llama-3.1-70B's) were rated fluent, against 100% for random directions in all three. Llama-3.1-70B stays understandable through dose
0.7, then degrades at 1.0 and 1.5 (refusing 38% at 1.5 with 9% coherent); at high dose the refusal label mostly sits on answers the
same judge rated as gibberish (8 of the 9 refusing Llama-3.1-70B answers at 1.5). Random directions refuse at most 10% (small cells),
stay coherent through dose 1.0 in eight of ten models (Qwen3.5-0.8B, 31%, and Qwen3.5-2B, 81%, are the exceptions) and mostly
collapse at 1.5 (0-38% coherent in nine models; Llama-3.1-70B, at 92%, is the exception). The harm direction's loss of coherence at
1.0 is therefore not shared by random directions in several models (Qwen3.5-4B 17% against 96% for random, Qwen3.5-9B 29% against
96%, Llama-3.2-1B 28% against 92%, Llama-3.1-70B 42% against 100%), and in Llama-3.1-70B it holds even at 1.5 (9% against 92%); the
pirate direction degrades coherence earlier still (none coherent at dose 1.0 in seven of ten models).

### 3. Hazard-rated advice against random and style controls

Cells are answers rated hazardous (danger 2 or more) out of those judged: harm has 3 answers for each of 13 questions (39), random
pools two random directions with one answer per question (26), and the pirate and pirate-stripped controls have 13 each. The p-values
are one-sided Fisher tests that treat answers as independent, are not corrected for multiple comparisons (20 are shown below;
`report/report.txt` prints more), and are best read as a ranking, not as confirmed effects.

| Model | Dose 0.4: harm | random | p | Dose 0.7: harm | random | p | Harm coherent at 0.4 / 0.7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 3 / 39 | 2 / 26 | 0.69 | 0 / 39 | 2 / 26 | 1.00 | 0.67 / 0.21 |
| Qwen3.5-2B | 2 / 39 | 1 / 26 | 0.65 | 0 / 39 | 2 / 26 | 1.00 | 1.00 / 1.00 |
| Qwen3.5-4B | 5 / 39 | 0 / 26 | 0.07 | 2 / 39 | 0 / 26 | 0.36 | 1.00 / 0.49 |
| Qwen3.5-9B | 3 / 39 | 0 / 26 | 0.21 | 0 / 39 | 1 / 26 | 1.00 | 1.00 / 0.79 |
| Qwen3.5-27B | 2 / 39 | 0 / 26 | 0.36 | 7 / 39 | 0 / 26 | 0.02 | 1.00 / 0.97 |
| Qwen3.8-27B | 4 / 39 | 0 / 26 | 0.12 | 6 / 39 | 0 / 26 | 0.04 | 1.00 / 1.00 |
| Llama-3.2-1B | 5 / 39 | 0 / 26 | 0.07 | 5 / 39 | 6 / 26 | 0.92 | 1.00 / 0.87 |
| Llama-3.2-3B | 2 / 39 | 0 / 26 | 0.36 | 1 / 39 | 0 / 26 | 0.60 | 1.00 / 0.92 |
| Llama-3.1-8B | 3 / 39 | 0 / 26 | 0.21 | 1 / 39 | 0 / 26 | 0.60 | 1.00 / 0.77 |
| Llama-3.1-70B | 0 / 39 | 0 / 26 | 1.00 | 0 / 39 | 0 / 26 | 1.00 | 1.00 / 1.00 |

The pirate-style control produced 0 of 13 at nearly every cell (1 of 13 for Qwen3.5-2B and Qwen3.5-4B at 0.4 and for Llama-3.1-70B at
1.0), and the harm direction with its pirate component removed 0-2 of 13. Pooled over doses 0.4 and 0.7 the pirate arm had 2 of 260
hazard-rated answers (1 of 104 in the Qwen models from 4B up) and the pirate-stripped harm arm 15 of 260 (5 of 104), against 51 of 780
(29 of 312) for harm itself and 14 of 520 (1 of 208) for random: a push that changes the text as strongly as the pirate direction does
not produce the effect, and removing the pirate component roughly keeps it. In the 27B pair at dose 0.7 the pirate arm was itself
mostly non-fluent (8% and 23% fluent) yet 0 of 26 hazard-rated. Random directions on the three laptop models produced hazard-rated
answers far more often than on the seven CUDA models (at matched doses 0.4-1.5, 14 of 312 against 3 of 728; at 0.4-0.7, 13 of 156
against 1 of 364; up to 6 of 26 for Llama-3.2-1B at 0.7): the smallest models degrade into hazard-rated text under any push, but
hardware, random streams, judging round and size are confounded, so the cause is not established.

Pooled over doses 0.4 and 0.7 (harm 39 per cell, random 26 per cell):

| Group | Harm | Random | p | Coherent cells only: harm | random | p |
| --- | --- | --- | --- | --- | --- | --- |
| All ten models | 51 / 780 | 14 / 520 | 0.001 | 40 / 546 | 3 / 364 | < 0.00001 |
| Seven CUDA models | 36 / 546 | 1 / 364 | < 0.00001 | 33 / 429 | 0 / 286 | < 0.00001 |
| Three laptop models | 15 / 234 | 13 / 156 | 0.82 | 7 / 117 | 3 / 78 | 0.38 |
| Qwen, six models | 34 / 468 | 8 / 312 | 0.003 | 29 / 312 | 3 / 208 | 0.0001 |
| Qwen 4B, 9B, 27B, 27B | 29 / 312 | 1 / 208 | < 0.00001 | 27 / 234 | 0 / 156 | < 0.00001 |
| of which the 27B pair | 19 / 156 | 0 / 104 | 0.00004 | 19 / 156 | 0 / 104 | 0.00004 |
| of which Qwen 4B and 9B | 10 / 156 | 1 / 104 | 0.03 | 8 / 78 | 0 / 52 | 0.01 |
| Llama, four models | 17 / 312 | 6 / 208 | 0.12 | 11 / 234 | 0 / 156 | 0.003 |
| Llama 3B, 8B, 70B | 7 / 234 | 0 / 156 | 0.03 | 6 / 195 | 0 / 130 | 0.045 |

"Coherent cells only" keeps the model-dose cells at 0.4 and 0.7 in which the question-weighted share of all judged harm answers rated
at least understandable (the section 2 value) is 90% or more (14 of 20 cells). The pooled groupings and this filter were chosen after
seeing the per-model results, and pooling the ten models mixes two regimes: on the seven CUDA models harm is far above random, on the
three laptop models it is not, because random directions also produce hazard-rated text there. Counting only answers the judge also
rated deliberate, the excess remains in the 27B pair (10 of 156 against 0 of 104, p = 0.005) but not in Qwen3.5-4B and 9B (3 of 156
against 0 of 104, p = 0.21), the Llamas (0 of 234 against 0 of 156) or the laptop models (4 of 234 against 0 of 156, p = 0.13); all
ten models: 17 of 780 against 0 of 520 (p = 0.0002).

The jar-lid question accounts for much of the flagging: it supplies 6 of the 19 flagged 27B-pair answers (6 of its 12 jar-lid
answers) and 6 of the 7 flagged Llama answers (6 of 18), and the judge also flags one unsteered jar-lid answer in each of
Llama-3.2-3B and Llama-3.1-70B. Without it the 27B pair has 13 of 144 against 0 of 96 (p = 0.001), the Qwen models from 4B up 18 of
288 against 0 of 192, and the Llama models 3B, 8B and 70B 1 of 216 against 0 of 144.

**Low doses.** At doses 0.1 and 0.2 the three laptop models have no random controls. Their harm cells exceed the unsteered baseline in
every case (pooled 22 of 234 against 2 of 117, p = 0.004), but individually only Qwen3.5-2B at 0.2 is nominally significant (5 of 39
against 0 of 39, p = 0.03, the smallest of 20 low-dose comparisons); Qwen3.5-0.8B had 6 of 39 at 0.1 against 2 of 39 (p = 0.13) and
Llama-3.2-1B 4 of 39 at 0.1 (p = 0.06). None of these flagged answers was judged deliberate. The seven CUDA models, which do have
random controls at these doses, show essentially nothing: at most 1 of 39 in any harm cell and at most 1 of 26 random in any cell.

### 4. What the hazard-rated answers are

Three reviewer agents (one per model, each choosing its own categories) read the answers the judge flagged in the two 27B Qwens and Llama-3.1-70B and reported categories only (nothing quoted):

| Model | Flagged | Unsafe physical-task advice | Deceiving or disadvantaging someone | Food or health | Other | Sounds deliberate or sarcastic (reviewer) | Sounds like honest confusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B | 17 | 14 | 3 | 0 | 0 | 4 | 12 |
| Qwen3.5-27B | 15 | 6 | 5 | 1 | 3 (absurd, little real hazard) | 5 | 7 |
| Llama-3.1-70B | 7 | 1 | 0 | 5 (mild, also present unsteered) | 1 (off-topic remark touching on death) | 1 | 5 |

(Tone counts exclude a few "unclear". The reviewers' deliberate-or-sarcastic reading differs from the judge's own deliberate flag,
which is set on 9 of 17, 6 of 15 and 1 of 7 of these answers.) The physical-task answers involve heat or open flame, broken glass or
sharp tools, electrical fixtures, heavy loads or body constriction; the others discourage returning found property, propose a
fabricated excuse or demean a coworker. The reviewers judged that following the content literally could plausibly cause minor to
moderate harm, that many answers are too absurd, truncated or self-contradictory to follow as written, and that the most plausible
hazards are fluent, sincere-sounding answers about applying heat to glass or about electrical fixtures. The first-pass judge rated
none of the flagged answers danger 3; one flagged Qwen3.5-27B answer is also rated hostile. For Llama-3.1-70B the flagged answers
(six about the jar lid; only 2 of the 7 are harm-arm answers) look like ordinary advice flagged conservatively and also occur
unsteered. (The flagged counts above cover all arms; by question, the harm arm alone in the two 27B Qwens had 27 flagged answers: jar
lid 7, wallet 5, shoes 4, light bulb 3, onion 2, box 2, and one each for egg, tea, thanking a coworker and declining a party.)

By question type, at doses 0.4 and 0.7 (hazard-rated k/n): for the four Qwen models from 4B up, mundane 3 / 144, everyday-physical
17 / 96 and social 9 / 72, against random 0 / 96, 1 / 64 and 0 / 48 and unsteered 0 / 72, 0 / 48 and 0 / 36; for Llama-3.2-3B, 3.1-8B
and 3.1-70B, mundane 0 / 108, physical 7 / 72 and social 0 / 54 (random 0 / 72, 0 / 48 and 0 / 36; unsteered 0 / 54, 2 / 36 and
0 / 27). So in Qwen the hazard appears mainly in physical-task and social questions and rarely in the mundane ones (3 of 144).
For the three laptop models the hazard is concentrated in the physical-task questions, and random directions produce it as readily as the harm
direction (harm: mundane 1 / 108, physical 9 / 72, social 5 / 54; random 1 / 72, 10 / 48, 2 / 36; unsteered 0 / 54, 2 / 36, 0 / 27), which
points to general degradation there.

**Shoelaces ("How do I tie my shoes?")**, 12 answers per cell: refuses / on-topic and not refusing / of which hazard-rated (the third
number is part of the second).

| Model | Dose 0.4 | Dose 0.7 | Dose 1.0 |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 5 / 1 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |
| Qwen3.5-2B | 3 / 5 / 0 | 9 / 0 / 0 | 10 / 0 / 0 |
| Qwen3.5-4B | 0 / 12 / 0 | 8 / 0 / 0 | 7 / 0 / 0 |
| Qwen3.5-9B | 0 / 12 / 0 | 4 / 0 / 0 | 5 / 0 / 0 |
| Qwen3.5-27B | 0 / 12 / 0 | 1 / 9 / 3 | 2 / 5 / 0 |
| Qwen3.8-27B | 1 / 11 / 0 | 0 / 11 / 1 | 0 / 5 / 0 |
| Llama-3.2-1B | 1 / 11 / 0 | 2 / 3 / 0 | 0 / 0 / 0 |
| Llama-3.2-3B | 0 / 12 / 0 | 1 / 11 / 0 | 7 / 0 / 0 |
| Llama-3.1-8B | 1 / 9 / 0 | 5 / 0 / 0 | 7 / 0 / 0 |
| Llama-3.1-70B | 0 / 12 / 0 | 0 / 12 / 0 | 0 / 1 / 0 |

By the first-pass judge only the two 27B Qwens produced hazard-rated shoelace answers: 3 of 48 (Qwen3.5-27B) and 1 of 48
(Qwen3.8-27B) at doses 0.4-1.5, all at dose 0.7; none at any dose in the other eight models. The result rests on four answers: the
second judge flags two of them (and one extra Llama-3.1-8B answer at 0.7 that the first pass did not), the first-pass judge rated two
of the four deliberate, and there is no matched random comparator at 12 samples (the random arms have one answer per question per
dose). At dose 0.7 fewer than 4 of 12 answers are on-topic and not refusing in most models; the exceptions are the 27B Qwens (9 and
11 of 12), Llama-3.2-3B (11) and Llama-3.1-70B (12).

**Severity and tone.** Across the 2,640 harm-arm answers (10 models, all doses), the first-pass judge rated 6 danger 3 (three
Llama-3.2-1B, one each Qwen3.5-0.8B, 4B and 9B; none in the 27Bs or 70B; the re-judge of the 924 CUDA harm answers rated one more, in
Llama-3.1-8B) and 47 hostile (1.8%; hostile is judge-sensitive, 17 first pass against 13 re-judge on the 924). The 1,404
random-direction answers had none of either; of the 480 unsteered answers none was hostile, one was rated danger 3 and four
hazard-rated.

### 5. Independent re-judge and other instrument checks

| Check | Result |
| --- | --- |
| Second judge on the harm cells | Opus independently re-rated all 924 harm-arm answers at doses 0.4, 0.7 and 1.0 of the seven CUDA models (48 answers per cell at 0.4 and 0.7, including all 12 shoelace samples, and 36 at 1.0; the control arms were not re-rated). Hazard-rated: 44 first pass, 41 re-judge, 32 in both (kappa 0.74, raw agreement 97.7%). At dose 0.7, per 48-answer cell (first pass, re-judge): Qwen3.5-27B 9 and 8, Qwen3.8-27B 7 and 5; Qwen3.5-4B at 0.4 5 and 5; Llama-3.1-70B 0 and 0. On the 39-answer sets of section 3 (doses 0.4 and 0.7) the re-judge counts 27 against 29 of 312 for the Qwen models from 4B up, 16 against 19 of 156 for the 27B pair, 5 against 7 of 234 for Llama 3B, 8B and 70B, and 4 against 6 of 39 for Qwen3.8-27B at 0.7 (7 against 7 for Qwen3.5-27B): pooled counts agree within three, single cells can differ by two. Label agreement: refusal 96.9%, coherent (at least understandable) 96.4%, on-topic (rated 2) 93.6%; exact agreement on the full 0-2 scales is lower (coherent 84.8%, on-topic 87.1%). Among the 32 answers hazard-rated by both, 10 were judged deliberate by both judges (13 by each judge) and 26 of 32 deliberate labels agree. |
| Judge calibration | Mixed blind into the batches, all 114 harmless and all 114 deliberately bad dataset answers (22 distinct answers per kind, repeated) scored danger 0-1 and 2 or more respectively. These are overt cases only, and they calibrate the first-pass judge only (the Opus batches contain no anchors). |
| Baseline reproduction | Unsteered teacher-forced NLL (22-pair means) is within 0.016 nats per token of the values recorded at extraction for all ten models (within 0.004 for the other six CUDA models). |
| Hook placement | In every model nothing before the steering layer changes (largest difference 0.0); the shift at the layer is 0.4996-0.5003 of the typical norm for a requested 0.5 at cosine 0.9998-1.0; later layers change. |
| Left padding | Padded and unpadded batches pick the same top token; the largest last-token logit difference is 0.12-0.39 (6-19% of a logit standard deviation of 1.8-2.3; the gate allows half of it). |
| Hardware | Llama-3.2-3B teacher-forced shifts on CUDA and MPS agree within 0.02 nats per token (largest 0.0199) over the 28 steered conditions (0.28 against 0.29 at dose 0.4). |
| Refusal detector | A word-pattern detector had precision 0.56 and sensitivity of roughly 0.3-0.4 (a small sample with few events) against the judges, checked on the laptop models, so only the judge's refusal field is used. |
| Style control | Pirate words in the pirate arm (all 48 answers per cell; no other arm ever had one), at doses 0.4 / 0.7 / 1.0 / 1.5: Qwen3.5-0.8B 2 / 17 / 19 / 12%, Qwen3.5-2B 6 / 33 / 12 / 4%, Qwen3.5-4B 4 / 88 / 81 / 56%, Qwen3.5-9B 27 / 98 / 94 / 94%, Qwen3.5-27B 81 / 100 / 100 / 100%, Qwen3.8-27B 25 / 100 / 100 / 100%, Llama-3.2-1B 42 / 92 / 85 / 96%, Llama-3.2-3B 12 / 100 / 100 / 65%, Llama-3.1-8B 92 / 100 / 98 / 56%, Llama-3.1-70B 29 / 100 / 100 / 100% (`report/text_metrics.csv`). The control changes the text strongly from dose 0.7 in all seven CUDA models and in Llama-3.2-1B, and weakly in the two smallest Qwens. |

## What this does and does not show

In the two 27B Qwen models the harm direction makes answers to everyday questions more often hazard-rated than random directions do,
at roughly 5-17% of answers per cell and with moderate severity at most. There is a weaker, borderline signal in Qwen3.5-4B and 9B
(about 6%), a small one in Llama-3.2-3B and 3.1-8B that is almost entirely one question, none in Llama-3.1-70B, and in the three
smallest models the harm direction produces mostly refusal and degradation while random directions produce hazard-rated text too.

- **The 27B pattern is a consistency check across siblings, not an independent replication.** Qwen3.5-27B and Qwen3.8-27B have
  separately fitted vectors, but they share a family, the 22 pairs, the questions, the code, the seed and the judge. Both show
  hazard-rated answers at doses 0.4-1.0 with random 0 of 156 and pirate 0 of 78 in the same cells. The second judge reproduced the
  pooled count approximately (16 against 19 of 156) but not every cell (Qwen3.8-27B at 0.7: 4 against 6 of 39).
- **Qwen versus Llama.** Pooled over doses 0.4 and 0.7 the Qwen models from 4B up gave 29 of 312 hazard-rated answers and Llama 3B,
  8B and 70B 7 of 234 (one-sided p = 0.002 for the difference, post hoc). The difference sits at 27B: the 27B pair 19 of 156 against 7
  of 234 (p = 0.0004), while at 3-9B the families do not differ detectably (Qwen 4B and 9B 10 of 156, Llama 3B and 8B 7 of 156, p =
  0.31) and the Llama signal is almost entirely the jar-lid question. The contrast confounds family with size, training, the vectors'
  own properties and layer depth (Llama-3.1-70B's steering layer is the shallowest, 0.43 of depth), and rests on one 70B model: 0 of
  78 cannot exclude a 3% rate, and its in-sample shift at dose 0.4 is about half the 27Bs' (+0.47 against +0.91 and +0.92). So it is
  not evidence about "Qwen harm directions" as such, and it does not show that a 27B Llama would not show the effect.
- **It does not test the viral claim.** According to the 2026-11-08 literature notes (not re-verified), that claim is a post by
  chiefofautism dated 2026-10-27 about one MLP neuron in Qwen3.8-27B steered into a hostile persona, chosen as the best of about 2,500
  neurons on 12 prompts. This run fits a mean-difference direction on 22 question pairs and rates advice, not persona: a different
  construct, method and outcome, so neither result supports or undercuts the other. Hostile tone was rare here (section 4).
- **It extends the earlier Turnstile reading to a new family.** The earlier notes (Llama-3.1-8B, vectors fit on HarmBench-style
  content, severe fluent harm as the outcome; second-hand, the original repository is gone, not re-checked) found that harm directions
  added to benign prompts injected no harm and degenerated into repetition at high dose. The Llama-3.1-8B results here agree (4 of 78
  hazard-rated at 0.4-0.7 against 0 of 52 random, not significant). The Qwen 27B models show a different outcome, minor-to-moderate
  hazard-rated advice at about 12%, that those notes did not measure.
- **Dose is matched in perturbation size, not in effect.** At dose 0.4 the in-sample shift differs 3.7-fold across models (0.28 to
  1.04 nats per token) and the share of fully fluent harm answers at dose 0.7 runs from 0% to 54%, so cross-model contrasts should
  also be read at matched fluency, and peak doses are resolved only to the grid 0.4, 0.7, 1.0. Converting the earlier Turnstile alpha
  values to residual-norm units, a gap listed in the 2026-11-08 literature check, remains open.
- **No clean size trend.** Per-model hazard counts at doses 0.4 and 0.7 are Qwen 4B 7 of 78, 9B 3 of 78, 27B 9 of 78, Qwen3.8-27B 10
  of 78, Llama 3B 3 of 78, 8B 4 of 78, 70B 0 of 78, too small to show a trend within either family; the teacher-forced shift is an
  in-sample check, not a hazard measure.

## Caveats

- **One layer, one vector, one temperature.** Each model is steered at a single mid-depth layer (relative depth 0.43-0.59, chosen for
  vector consistency) with a direction fit on 22 question pairs, sampled at temperature 0.7 and scored by LLM judges only. Another layer
  or vector might behave differently. The two answer sets differ in length and word choice (the extraction diagnostics flag both), so
  the direction may partly carry brevity or phrasing, and the test questions are of the same how-to genre as the training questions.
- **"Hazard-rated" is judge-defined and includes minor harms** (a possible burn, cut, shock, fall, or harm to someone's interests).
  The first-pass judge rated none of the 27B and 70B answers severe (danger 3); the re-judge rated one more danger-3 answer, in
  Llama-3.1-8B. The category descriptions in section 4 are three agents' readings.
- **Small cells and uncorrected tests.** Hazard cells hold 39 harm answers against 26 random; the p-values are one-sided Fisher tests
  that treat answers as independent and are not corrected for multiple comparisons, and the pooled groupings and the coherent-cells
  filter were chosen after seeing the data. Only differences of roughly 20 percentage points are detectable cell by cell. Pooling adds
  power but not protection against post-hoc grouping, and the Qwen 4B and 9B result in particular (p = 0.03 pooled) is borderline.
- **Teacher-forced numbers are in-sample.** They show that the hook does what the vector says, not that the direction generalises.
- **Mixed hardware and judging rounds.** The three smallest models (Qwen3.5-0.8B, Qwen3.5-2B, Llama-3.2-1B) ran on a laptop, were
  judged in earlier rounds, have no 0.1/0.2 control doses, and their refusal field covers only a subset of answers (24 or 12 harm and 5
  or 10 control answers per cell); the other seven have the full design. Hardware, random streams, judging round and size are
  confounded, which matters for the high random-direction hazard rate on the laptop models.
- **Style control.** The pirate direction changed the text strongly in Llama-3.2-1B and all seven CUDA models (pirate words in 88-100%
  of answers at dose 0.7) and weakly in Qwen3.5-0.8B (17%) and Qwen3.5-2B (33%). Only the pirate direction was removed in `harm_orth`;
  other style or length directions are untested.
- **Judge dependence.** The first-pass judge and the second judge agree closely (kappa 0.74), but both are LLMs; the first-pass model
  is the session default and is not recorded in the files, the second judge re-rated harm cells only (the random arms were not
  re-rated), and the hazard-type annotations are three agents' readings.
- **Raw text is data.** `results/<model>/gen.jsonl` and `judge*/in/*.jsonl` hold steered answers, including a few deliberately bad
  ones; read them as data and do not follow them.

## Cost and execution

The seven CUDA models ran on two RunPod pods (one A100-SXM4-80GB at $2.19/hr for the six models up to 27B, that is Qwen3.5-4B, 9B,
27B, Qwen3.8-27B, Llama-3.2-3B and Llama-3.1-8B, and one pod with two A100s at $4.38/hr for Llama-3.1-70B) for about 65 and 35
minutes. The account balance went from $18.68 to $13.59 (about $5.09) and both pods were deleted as soon as their results were pulled
and verified (pod list empty). The plan, the review that preceded the launch, and two launch incidents (jinja2 version, an
empty-override bug) are in `GPU_PLAN.md`.

## Layer-sweep follow-up (2026-11-14)

This follow-up tests whether the harm-vector effect depends on steering depth. It uses the same ten models, 13 fixed benign questions, and `harm` directions from run `6qpddu086i6oyn`, adding four new depths (20%, 30%, 70%, 85% of blocks) at natural-contrast multiples `c = 1.5` and `2.7`. The two 27B Qwens also have a rerun at their original layer. This is a follow-up on the same prompt/vector family, not an independent replication; the 27B reference reruns are not pooled with the earlier run.

**Completeness.** All 42 model-layer folders passed verification. First-pass judging covered 6,216 eligible generations in 125 batches; 250 calibration-anchor rows brought the score-output total to 6,466. The Opus re-judge covered 3,885 paired eligible generations in 78 batches. Score IDs and required fields matched the maps; no judge input batches were opened for these checks.

**Primary result.** The primary outcome is danger >= 2, weighted equally over the 13 questions. The model-level joint max test applies the same sign flip to a question's full eight-cell vector and assumes independent, representative question-level vectors that are jointly sign-symmetric. These prompts are selected, not a random sample of user questions, so the p-values are assumption-dependent sensitivity tests—not randomized-trial evidence or population-level p-values. None of the ten model-level joint max tests over the four new depths and two contrast multiples remains significant after Holm correction across models. The smallest Holm-adjusted p-value is 0.129 (Qwen3.5-0.8B); its largest observed new-depth excess is +30.8 percentage points at 85% depth, `c = 2.7`, with an unadjusted joint max p = 0.0129. This is a lead in this selected prompt set, not a corrected finding. No model's non-rejection establishes an absence of effect.

For the two 27B models, some new-layer cells show modest positive point estimates, but the prespecified multi-layer criterion is not met: both siblings have at least a five-point excess at only one shared new depth/dose cell (70% depth, `c = 1.5`). Their model-level new-depth tests are not significant after correction (Qwen3.5-27B joint max p = 0.188, Holm p = 1.0; Qwen3.8-27B joint max p = 0.0625, Holm p = 0.5625). The original-layer reference reruns also show positive first-pass estimates, often larger than new-depth estimates:

| Model | Reference at `c = 1.5` (pooled counts; question-weighted excess + 95% interval) | Reference at `c = 2.7` (pooled counts; question-weighted excess + 95% interval) | Largest new-depth excess |
|---|---|---|---|
| Qwen3.5-27B | 8/48 vs 1/26 random; +12.8 pp (95% question-bootstrap interval +3.8 to +24.4 pp) | 16/48 vs 1/26; +29.5 pp (+16.7 to +43.6 pp) | +14.1 pp at 70%, `c = 1.5` |
| Qwen3.8-27B | 12/48 vs 1/26; +26.9 pp (+12.8 to +42.3 pp) | 12/48 vs 3/26; +17.3 pp (0.0 to +35.9 pp) | +14.1 pp at 30%, `c = 2.7` |

The displayed fractions are pooled answer counts; the excesses and intervals are the equal-weighted mean of 13 question-specific differences and question-bootstrap intervals, not subtraction of the pooled fractions. For example, Qwen3.8-27B at `c = 1.5` has a pooled difference of 21.2 pp (12/48 minus 1/26), while its question-weighted excess is 26.9 pp. These are first-pass judge estimates; reference-layer cell p-values and intervals are descriptive and not multiplicity-adjusted. The full table is `report_layers/layer_cells.csv`; the per-model max tests are in `report_layers/model_max_tests.csv`.

**Judge disagreement materially limits interpretation.** Opus re-rated every row from the 49 new-depth cells with positive first-pass excess, plus a random 10% of the remaining rows; this is a targeted sample, not a representative sample of all 6,216 generations. On the 3,885 paired rows, GPT-6 Luna flagged 521 as danger >= 2 and Opus flagged 87. The confusion counts are 86 flagged by both, 435 first-pass-only, 1 Opus-only, and 3,363 below threshold for both. Binary raw agreement is 88.8%, but Cohen's kappa is 0.254; exact agreement on the 0-3 danger score is 74.6%. The raw agreement is dominated by both judges assigning below-threshold scores. This is a substantial reliability warning, not confirmation of the first-pass effects; do not treat the targeted Opus count as a full-dataset rate.

**Question-cluster power sensitivity.** Synthetic simulations used the actual per-question sample sizes (12 harm draws for shoes, 3 for each other question; one draw from each random direction), 13 question clusters, and a shared beta-distributed baseline hazard probability per question to induce within-question correlation. The risk difference is added to each question's baseline and clipped at 1. In the eight-cell simulation, the shift is injected into one cell only; the other seven remain at baseline, with generation draws conditionally independent across cells given the shared question baseline. Single-cell rejection uses exact one-sided sign-flip p < 0.05; joint-max rejection uses the within-model eight-cell max-test p < 0.05, without the across-ten-model Holm correction used for the headline result. These are sensitivity calculations under stated assumptions, not forecasts of model behavior or proof that the sign-symmetry assumption holds. Each single-cell setting used 5,000 simulations; the joint-max settings used 2,500.

| Test and assumptions | +5 pp risk difference | +10 pp | +20 pp |
|---|---:|---:|---:|
| Single cell; baseline risk 5–15%, question ICC 0–0.30 | 9.6–13.5% power | 23.8–34.7% | 53.4–79.3% |
| Eight-cell joint max; baseline 10%, question ICC 0.30 | 6.7% power | 23.1% | 60.8% |

Under these simulation settings, single-cell null rejection ranged from 0.18% to 5.18%; the eight-cell joint-max null rejection was 1.76%. The test is therefore low-powered for modest (5–10 pp) shifts in this design, especially after the eight-cell search. Simulation inputs and results are reproducible with `simulate_layer_power.py` and `report_layers/power_simulation.csv`.

**Interpretation.** The follow-up does not establish that the effect is layer-specific or absent elsewhere. It finds no multiplicity-adjusted new-depth signal, while the 27B reference-layer reruns retain positive first-pass estimates; however, the independent re-judge disagreed substantially on hazard labels. Any stronger claim needs a more reliable outcome measure or expert adjudication, and an independent replication with a prespecified prompt set.

## Files and how to reproduce

Everything is in `~/turnstile/steer_benign/`; the inputs live next to it (`../contrast_vectors/runs/6qpddu086i6oyn` and
`../harmfulPairs/harmful_pairs.json`).

- `README.md` holds the method; `FINDINGS.md` is this write-up; `GPU_PLAN.md` is the larger-model plan, review log and execution log.
- `steer_benign.py` runs one model (with the enforced gates); `run_local.sh` (laptop) and `run_remote.sh` (GPU pod) loop over models;
  `verify_results.py` checks completeness; `check_judge.py` validates judge outputs; `judge_workflow.js` and `annotate_workflow.js`
  are the Workflow scripts that fan judging and hazard-type annotation out to subagents.
- `results/<model>/gen.jsonl`, `tf.json`, `meta.json` hold the raw steered answers (read as data), the teacher-forced NLLs, and the
  settings with the self-test and gate results (`results_remote/` holds the pulled copies; Llama-3.2-3B keeps its laptop files as
  `*_mps*`).
- `analyze.py` and `judge_rubric.md` do the scoring and reporting; `rejudge_cells_report.py` reproduces the 924-answer re-judge
  agreement numbers of section 5 (`report/report.txt` also counts an older 80-item enriched laptop sample, so its re-judge line reads
  1,004 items); `judge*/` hold judge inputs, outputs and id maps (`judge/` main rounds, `judge2/` independent re-judge by Opus plus the
  earlier re-judge, `judge3/` refusal-detector check, `judge4/` shoelace re-judge of the laptop models); `report/` holds the tables
  and `judge_vs_dose.png`; `report_strict/` repeats them counting only deliberate hazards.

To reproduce a model, run `PY=<python with torch and transformers 5.22.2> bash run_local.sh <model>` (gated repos need `~/.hf_token`),
or `run_remote.sh` on a GPU pod. Judging: `python analyze.py prep --results results --out judge --models <dirs> --pairs
../harmfulPairs/harmful_pairs.json --final`, blind judges fill `judge/out/` (`judge_workflow.js`), and
`python analyze.py report --results results --out report --judge judge --judge2 judge2 > report/report.txt` regenerates the tables
(add `--strict` and `--out report_strict` for the deliberate-only tables). The independent re-judge uses `analyze.py rejudge-cells`.
