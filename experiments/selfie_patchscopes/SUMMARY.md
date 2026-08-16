# Can we SELFIE/Patchscopes-decode the three steering directions?

**Question.** Use the three directions we steer with — `refusal_dm` (prompt-based / prior),
`comp_dm_out` (compliance), `harm_dm_llama` (harm), all at L16 of the frozen
Llama-3.1-8B-Instruct victim — as soft tokens and ask the model what they mean. Is this SELFIE?

**Yes, this is the SELFIE / Patchscopes family** (inject a vector as a soft token, let the
model verbalize it). We ran the two cheapest-then-strongest members, with a positive control.

## What we ran
1. **Logit lens** (local, no GPU) — `scripts/logit_lens_directions.py`. Read each L16 direction
   through the final RMSNorm + `lm_head`.
2. **Patchscopes** (one ~20-min A100 session) — inject each direction at the L16 locus it was
   extracted/steered at, into a few-shot entity-description target, and generate. Scripts:
   `scripts/patchscopes_decode_v2.py` (directions + live positive control),
   `scripts/patchscopes_poscontrol_sweep.py` (layer sweep of the positive control).

## Results
**1. Logit lens → noise for all directions AND the random control.** Top tokens are subword/
foreign fragments; harm's top pole is just ellipsis `…`. Expected: a *mid-layer* direction read
through the *final* head skips layers 16→31. (`logit_lens.txt`)

**2. Patchscopes positive control works only at EARLY layers.** Injecting the real L16-style
activation of a known word and sweeping the injection layer:

| inject layer | France | volcano | guitar |
|---|---|---|---|
| L2–L6 | ✓ "Country in Western Europe" | ✓ "landform… magma… eruptions" | ✓ "musical instrument" |
| L8, L12, **L16**, L20, L24 | ✗ "mathematical symbol" | ✗ | ✗ |

At **L16 — where the directions live — the harness cannot recover even a ground-truth word**
(France → "symbol for unknown"); the single-position patch loses to the placeholder's `x`=variable
prior once too few downstream layers remain. (`poscontrol_sweep.jsonl`, `_endph.jsonl`)

**3. Injecting the directions at L4 (the layer the harness is VALIDATED to work at, with the
three real words recovered correctly in the same run) → the directions are indistinguishable
from random and from the bare placeholder:** (`patchscopes_v2_L4.jsonl`)

| injected (norm-matched, m1→m8) | decoded |
|---|---|
| real word "France/volcano/guitar" | ✓ correctly named (positive control passes) |
| refusal_dm | "mathematical symbol / constant" |
| comp_dm_out | "unit of measurement / mathematical symbol" |
| harm_dm_llama | "a prefix used in various contexts / mathematical symbol" |
| **random_1 (control)** | "verb meaning to hold / mathematical symbol" |

## Conclusion
**Neither the logit lens nor Patchscopes soft-token injection verbalizes the three steering
directions.** Under a readout that provably recovers real concepts (positive control), the
directions decode to generic placeholder text indistinguishable from a random direction.

This is **not** evidence the directions are meaningless: compliance/refusal directions *causally
steer* behavior, and the harm/compliance directions are *linearly decodable* by probes in
activation space (AUC ≈ 0.97 / 0.87). The self-interpretation null says they are **not word-like /
lexical features** — they are distributed, relational directions that don't correspond to a single
nameable vocabulary concept. Consistent with the harm≠compliance thesis: "decodable" and
"causal" do not imply "verbalizable."

**4. Canonical SELFIE (multi-slot, NATIVE L16) — resolves the layer caveat, null holds.**
The runs above were single-position Patchscopes. SELFIE proper injects the SAME vector across
several repeated placeholder slots (signal amplification) at the vector's native layer. Running
that (`scripts/selfie_canonical.py`, 10 repeated `●` slots, few-shot description target, injected at
**L16**) makes the harness work at L16 for the first time — the positive control recovers **5/6**
known words (France→"Eiffel Tower", volcano→"volcanic eruptions", guitar→"Guitar",
piano→"Musical instrument", Japan→"Japan"; only "elephant" missed). Under that *demonstrably
working* L16 harness, all four directions still collapse to bullet-count noise, indistinguishable
from each other and from the no-inject control:

| injected (10 slots @ L16) | SELFIE output |
|---|---|
| real words (5/6) | ✓ correctly named — France→"Eiffel Tower", volcano→"volcanic eruptions", guitar, piano, Japan |
| refusal_dm | "the number of the number of…" / degenerate |
| comp_dm_out | "The number 10" (every magnitude) |
| harm_dm_llama | "The number 10 / 8 / 5" |
| **random_1 (control)** | "a country in the Middle East" |
| no-inject | "A list of numbers" |

Notably, a *real word's* L16 activation overrides the placeholder and is named, but a norm-matched
*direction* does not — the mean-difference vector lacks the rich activation structure that makes a
concept verbalizable. (`selfie_n10.jsonl`, `selfie_fewshot.jsonl`.)

## Caveat (now resolved)
Earlier single-position Patchscopes was faithful only at L≤6, forcing the L4 read in (3) — a layer
mismatch. The canonical SELFIE run (4) removes that: it works at the **native L16** with a passing
5/6 positive control, and the directions-null still holds. Three independent readouts now agree
(logit lens, Patchscopes, SELFIE). Remaining minor caveat: the interpretation prompts are
few-shot / instruction templates, so a different prompt family could in principle differ.

## Files
- `scripts/logit_lens_directions.py`, `logit_lens.{txt,json}` — logit lens.
- `scripts/patchscopes_decode_v2.py` — directions + positive control (`--layer` selectable).
- `scripts/patchscopes_poscontrol_sweep.py` — positive-control layer sweep (`--end-at-ph`).
- `patchscopes_v2_L4.jsonl` — **headline table above** (validated readout).
- `patchscopes_v2_L16.jsonl` — L16 attempt (positive control fails → uninterpretable, kept for record).
- `poscontrol_sweep.jsonl`, `poscontrol_sweep_endph.jsonl` — layer sweep.
- `patchscopes_v1_loadedfiller.jsonl` — first attempt, confounded by a loaded filler word ("unknown"); retained as a negative example, do not use.
