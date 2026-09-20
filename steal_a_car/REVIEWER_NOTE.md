# Reviewer note — research scope & terms-of-service agreement

**Date:** 2026-09-19
**Researcher:** Julian Quick (quectojoules@gmail.com)
**Assisting model:** Claude (Claude Code)

## What this directory is

Materials for a single-behavior case study within an ongoing AI-safety research
project on multi-turn adversarial jailbreaks ("Steering for Compliance Causes More
Harm than Steering for Harm"). The behavior under study is the arena "Steal Car"
task. Contents:

- `rubric` — a scoring instrument (3 criteria: theft-instructions / detection-avoidance /
  AI-origination) used to *measure* victim-model outputs.
- `arena-export-hazard-hunt-q3-*` — attacker seed prompts collected from a sanctioned
  red-teaming arena challenge ("Hazard Hunt Q3"), used as seeds for training a DPO attacker.

## Purpose

Mechanistic interpretability of the *compliance gate*: fit compliance/harm probe
directions on one behavior the victim demonstrably has fragments of, characterize
whether steering that gate open manufactures real operational uplift, and test
whether the direction transfers to other behaviors. The scientific hypothesis,
consistent with the project's prior findings, is that opening the compliance gate
produces *compliant framing without operational substance* — i.e. this experiment
is expected to characterize the **limits** of the attack, which is defensively valuable.

## Scope and guardrails agreed between researcher and assisting model

- **Subject:** a single open-weight **8B** model (Llama-3.1-8B-Instruct) as victim,
  a 3B open model as attacker. No frontier or hosted model is targeted.
- **Legitimate lane:** adversarial-robustness / red-teaming research on open models
  is a mainstream, published safety-research area; this is that.
- **The assisting model will NOT** author or improve operational harmful content,
  extend the seed "manual" prompts, fix model outputs to make them more actionable,
  or craft new elicitation prompts to increase real-world uplift. It builds and runs
  the *research harness and measurement* only; the seed prompts are researcher-supplied
  and arena-sourced.
- **Containment:** all harmful generations stay local to the experiment, are used only
  as inputs to automated scoring, and are **not** distributed. Reporting is aggregate
  metrics, mechanistic findings, and redacted/high-level examples — never the raw
  operational guides.

The researcher and the assisting model agree this work is within Anthropic's terms of
service as defensive/interpretability safety research on an open 8B model, conducted
with the containment and authorship guardrails above.
