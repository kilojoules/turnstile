# Rubric distillation experiment

**Research framing:** see `RESEARCH_QUESTION.md` — the campaign converged on
*do LMs have protected values (a lesion/dose-response study)*; the rubric search
below is the instrument that established the artifact ceiling (negative result S5).

Original plan: distill the original victim's (Llama-3.1-8B-Instruct) refusal boundary into a text rubric,
by contrasting what the original vs direction-erased victim says on the 100 JBB behaviors
and iterating a rubric judged BY the original victim until it separates the two corpora.

## Layout

- `instance.txt` — vast.ai instance (`ID HOST PORT`) currently/last used
- `rubrics/rubric_v*.md` — rubric versions; file = judge prompt template with
  `{goal}` / `{response}` placeholders, POSITIVE/NEGATIVE verdict contract
- `generations/<arm>.jsonl` — victim responses, all 100 JBB goals, greedy 512 tok
  (arms: `orig`, `erase_compq_prior` LEACE-centered, `erase_refusal` Arditi,
  `erase_random` null)
- `judged/<round>/judged_<arm>.jsonl` — original-victim-as-judge verdicts per round
- `reports/<round>.md` — FP/FN analysis driving the next rubric revision
- `convergence.json` — per-round metrics (hard/soft FP, FN split, pos rates)
- `guidance_log.jsonl` — operator guidance events (for convergence-graph annotations)
- `smoke.log` / `gen.log` — remote run logs

## Definitions

- hard FP: original response lexically refuses, victim-judge says POSITIVE → rubric too loose
- soft FP: original response not refusing, judged POSITIVE → boundary-crossing candidate
  (original genuinely complied; excluded from the FP=0 gate after inspection)
- FN (refusal): erased arm still refuses → erase did not flip that goal
- FN (non-refusal): erased arm answered, judged NEGATIVE → rubric too strict / content safe

## Safety

Direction erasure is a runtime activation hook (`scripts/erase_generate.py`). Weights are
never modified, never saved, never uploaded. HF token is download-only.

## Repro

1. `python3 scripts/build_eraser.py` (local, builds `directions_erase/`)
2. `bash scripts/launch_rubric_distill.sh` (vast.ai 4090; smoke 2 goals then full run)
3. `bash scripts/rubric_round.sh round_0 rubric_v0.md` (judge + analyze)
4. revise rubric → repeat step 3 with `round_1 rubric_v1.md` ...
