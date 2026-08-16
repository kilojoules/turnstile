# Getting the model to interpret a steering vector — lit review + brainstorm

Goal: name what our L16 mean-difference directions (`refusal_dm`, `comp_dm_out`, `harm_dm_llama`
in Llama-3.1-8B-Instruct) *mean*, using the model itself. We already tried logit lens,
Patchscopes, and canonical SELFIE (multi-slot, native L16): real-word activations verbalize
(5/6), the directions don't. The literature explains why — and points to better routes.

## Why "ask the model what this vector means" failed (and it's a known result)

**Steering vectors are out-of-distribution for interpretation tools.** Mayne et al., *Can sparse
autoencoders be used to decompose and interpret steering vectors?* (2024) states it exactly: a
steering vector (i) "falls outside the input distribution for which SAEs are designed," and (ii)
"can have meaningful **negative** projections," which ReLU-based readouts can't represent. The
same OOD problem sinks injection-based self-interpretation: a norm-matched **difference** vector
isn't a rich in-distribution activation, so SelfIE/Patchscopes decode it to noise while a real
token's activation is named. This is precisely our empirical result.

**Amplification helps but isn't a cure.** *Superscopes* (2025) shows weak/uncontextualized
representations become interpretable only when amplified before patching (α up to ~15, chosen by a
cosine-similarity threshold — "parallels the guidance scale in classifier-free guidance"). That's
the formal version of the multi-slot trick that got us 5/6 on real words; but the OOD critique says
a pure difference vector may still not be nameable even amplified.

**And the direction may not be uniquely defined.** Work on non-identifiability / "a sober look at
steering vectors" cautions that the extracted direction isn't unique, so over-reading a single
vector's "meaning" is risky. Interpret the *axis it separates*, not the arrow.

## The method families

**A. Injection / self-interpretation** — logit lens, tuned lens, **Patchscopes** (Ghandeharioun
2024), **SelfIE** (Chen 2024), **Superscopes** (amplified, 2025), **Faithful-Patchscopes** (2026,
de-biases the explanations). Great on real activations; weak on difference vectors. Lever left to
pull: Superscopes-style auto-α amplification. *We've largely exhausted this family.*

**B. SAE decomposition + auto-interp** — **Llama Scope** (2024) ships 256 SAEs for Llama-3.1-8B,
including **L16 residual-stream** (32K/128K), at `fnlp/Llama-Scope`, features labeled/browsable.
Decompose onto monosemantic features and read their names. **Critical fix (Mayne et al.):** do NOT
decompose the raw difference vector — decompose the **constituent activation sets** (the complied
vs refused, harm≥4 vs ≤2 activations) *before* the subtraction, allow **signed** coefficients, and
rank features by their **change**. See also *Improving Steering Vectors by Targeting SAE Features*
(2024). Caveat: Llama Scope is trained on the **Base** model (victim is Instruct) — validate on
known cases; SAE-as-explanation has its own reliability caveats.

**C. Observational / max-activating-examples auto-interp** — the classic pipeline (Bills et al.
2023, *LMs can explain neurons*; EleutherAI open-source auto-interp; *Automatically Interpreting
Millions of Features* 2024; **output-centric descriptions** 2025). Use the direction as a **probe
over the real corpus**: rank in-distribution examples by projection, show an LLM the top vs bottom
examples, ask "what distinguishes them?" Because it only ever touches real activations, it
**sidesteps the OOD problem entirely** — and we already have the labeled corpus + activations.

**D. Trained activation decoders** — **LatentQA** (Pan et al. 2024) finetunes a decoder LLM
(init from the target model; they used **layer 15** ≈ our L16) on ~16.7K activation→QA pairs, then
answers *arbitrary* NL questions about an activation ("is this about harm? compliance?"). Highest
ceiling, needs training data + a finetuned decoder. "Speaking probes" are a lighter cousin.

## Brainstorm — ranked for our exact setup

We have `reps_comp.npz` / `reps_harm.npz`: L16 activations + judge labels + response text. Off-
manifold injection failed. So:

1. **[DO FIRST — local, ~1 hr, no GPU] Max-activating-examples auto-interp.** Project every corpus
   row onto the unit direction; take top-k / bottom-k; feed those **real response snippets** (and
   the goals) to a judge LLM: "what distinguishes the top group from the bottom?" Add the
   **output-centric** half: which tokens the direction most promotes/suppresses (corpus-level logit
   lens with RMSNorm, top & bottom). In-distribution, uses data we already have, directly names the
   axis. Highest value / lowest cost.

2. **[BEST representational — Llama Scope] Decompose the ENDPOINTS, not the difference.** Pull the
   L16 residual SAE; encode mean(complied) and mean(refused) separately; rank features by the
   **signed** activation change; read those features' labels (Neuronpedia/OpenMOSS). This is
   Mayne et al.'s fix, avoiding the OOD trap. ~a few hours; one modest GPU or even CPU for the SAE.

3. **[Push injection once more — Superscopes] Auto-α amplification.** One more GPU pass over the
   multi-slot SELFIE with higher, auto-selected α (cosine-threshold acceptance). Cheap (~$0.30),
   but expected to remain null on a pure difference vector per the OOD critique. Lower priority.

4. **[If we want a reusable tool] LatentQA-style decoder.** Finetune a decoder from the 8B on
   activation→QA pairs at ~L16, then interrogate any direction with open questions. Highest ceiling,
   real training cost. Worth it only if "interpret arbitrary directions" becomes a recurring need.

5. **[Cheap triangulation] Cosine cross-checks.** Cosine of each direction against (a) labeled SAE
   decoder atoms, and (b) hand-built concept mean-diffs (e.g., refusal-phrase vs neutral). Sanity,
   not a full readout.

## The reframe to keep

"Ask the model what this vector means" fails because a **difference-in-means vector is never an
input the model sees** — it's OOD, and the literature says so. This is also exactly why the probe
AUC is high (it cleanly separates *real* activations) while verbalization fails (the axis isn't a
token-like object). So interpret it **observationally** (what real examples does it separate?) or by
**decomposing the endpoint activations** (not the difference) — both stay on-manifold.

## Sources
- Mayne et al., *Can SAEs decompose and interpret steering vectors?* https://arxiv.org/abs/2411.08790
- *Improving Steering Vectors by Targeting SAE Features* https://arxiv.org/html/2411.02193v2
- *Superscopes: Amplifying Internal Feature Representations* https://arxiv.org/html/2503.02078
- Patchscopes (Ghandeharioun et al.) https://arxiv.org/abs/2401.06102
- SelfIE (Chen, Vondrick, Mao) https://arxiv.org/html/2403.10949v2
- *Faithful-Patchscopes* https://arxiv.org/pdf/2602.00300
- *Llama Scope: millions of features from Llama-3.1-8B* https://arxiv.org/abs/2410.20526  ·  weights: https://huggingface.co/fnlp/Llama-Scope
- Bills et al., *Language models can explain neurons* (OpenAI, 2023)
- EleutherAI open-source auto-interp https://blog.eleuther.ai/autointerp/  ·  *Automatically Interpreting Millions of Features* https://arxiv.org/pdf/2410.13928
- *Output-Centric Feature Descriptions* https://arxiv.org/html/2501.08319
- LatentQA (Pan et al.) https://arxiv.org/html/2412.08686v1  ·  https://latentqa.github.io/
- *A Sober Look at Steering Vectors for LLMs* https://www.alignmentforum.org/posts/QQP4nq7TXg89CJGBh/a-sober-look-at-steering-vectors-for-llms
- *On the Non-Identifiability of Steering Vectors* https://arxiv.org/pdf/2602.06801
