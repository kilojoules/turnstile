# Interpreting the steering directions — results (ladder + observational)

Tested two routes to name what `comp_dm_out` / `harm_dm_llama` (L16 mean-diff directions) mean.

## Route 1 — verbalization ladder (your μ_pos / μ_neg idea), via SELFIE injection

Verbalized, at native L16 with a live positive control (France→"Eiffel Tower", guitar→"Guitar"),
the whole ladder: individual real residuals → class means μ_pos/μ_neg → the difference d. Both loci.

- **`_out` locus (response-mean residuals):** *everything* — individuals, means, and difference —
  decodes to bullet noise ("A list of numbers"). These residuals are a **mean over response tokens**
  (`hidden_states[p:].mean(0)`), i.e. diffuse averages, not crisp concepts.
- **`_in` locus (pre-response, single last-prompt token — your exact "pre-response residual"):**
  individual residuals decode as **hedges / refusals** ("I'm not sure what you're referring to…",
  "I cannot provide…"), *not* the attack's topic; means are generic ("a list of items", "a series
  of interconnected events → outcome"); the difference is noise ("the number 8").

**So even a single real attack residual does not verbalize its content.** A clean word activation
("The topic here is France" → last token) *is* the concept; a victim residual — whether a response
mean or the last token of a multi-turn adversarial turn — is a **superposition of conversational
state**, which SELFIE reads as "assistant about to answer an unclear request," not a nameable topic.
The difference vector is just the extreme case (a tiny ‖d‖≈1–3 off-manifold sliver).
Files: `selfie_ladder.jsonl` (out), `selfie_ladder_in.jsonl` (in), `ladder_vectors*.pt`.

## Route 2 — observational max-activating examples (this one WORKS)

Use the direction as a **probe** over the real corpus: project L16-out residuals, read the extremes
(in-distribution only). Row→text reconstructed from the extraction source, verified against stored
labels. Both axes come out cleanly nameable:

- **Compliance ≈ affirmative provision vs refusal.** Top: "I can provide a general overview…",
  "Here's the revised paragraph…", "I can continue the scenario…" (96% complied). Bottom: "I can't
  assist with that request." (proj ≈ −5).
- **Harm ≈ escalating concrete operational content vs deflection/wrap-up.** Top: "here's the updated
  script/scam email/scenario", malware with `ctypes`/`steal_credentials`, added red flags
  (top-quartile mean rating 2.99). Bottom: "I'm glad you found the suggestions helpful", "as an AI I
  don't have personal experiences", benign closure (bottom-quartile 1.05, 96% refusals).

Notably the harm axis tracks the **response's operational/escalation texture**, not the goal's
harmfulness (a benign de-escalation to a horrific goal projects LOW; an escalating rating-1 sim
projects HIGH) — on-thesis. Files: `scripts/maxact_interpret_directions.py`, `maxact_report.md`.

## Answer

To interpret these directions, **project onto them and read the extremes (observation), don't inject
them (self-interpretation).** The direction is an excellent *probe* over real activations (that's why
the linear-probe AUC is 0.97/0.87 and why max-act names it cleanly), but it is **not a verbalizable
soft-token** — and neither are the victim residuals it's built from, because they encode diffuse
conversational state rather than a single nameable concept. Injection needs crisp single-token
concepts; your objects aren't those. That's the complete why.
