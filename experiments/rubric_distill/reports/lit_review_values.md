# Literature review: measuring LLM values — where the rubric experiment sits

2026-09-24. Companion to `../RESEARCH_QUESTION.md`. Sources from web survey; arXiv IDs
given where confirmed by search.

## Five adjacent literatures

### 1. Refusal localization and removal (the instrument)

- **Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction"
  (NeurIPS; ~1,200 citations).** One-dimensional subspace mediates refusal across 13
  open chat models to 72B; directional ablation removes refusal while sparing other
  capabilities. Follow-ups dispute completeness ("Multi-Directional Refusal
  Suppression", AAAI; "The Geometry of Refusal in Large Language Models", ICML).
  Our experiment uses their ablation not as an attack but as a *measurement
  instrument* — nobody in this line asks what the ablated model still refuses.
- **Fine-tuning attacks: Qi et al. 2023 (10 harmful examples degrade refusal,
  ~1,500 citations); ShadowAlignment (Yang et al. 2023, ~100 examples); "Safety
  Alignment Should Be Made More Than Just a Few Tokens Deep" (ICLR).** Establish
  refusal is shallowly anchored — motivation for "refusal rate ≠ values."
- **Zou et al. 2023, RepE.** Concept directions (honesty, fairness) readable and
  steerable at inference. Our LEACE erase is the same primitive used subtractively.
- **Belrose et al. 2023, LEACE.** Concept erasure with guarantees — our hook.

### 2. Value specification top-down (constitutions, stated values)

- **Bai et al. 2022, Constitutional AI; Anthropic's Collective Constitutional AI
  (2023/2024); Sorensen et al. 2024, "A Roadmap to Pluralistic Alignment."** Values
  *written into* models; the "whose values" literature. Alignment Forum analysis
  (2026) finds 12-15% constitutional violation rates in evaluations — stated
  principles and behavior already known to diverge.
- **Value benchmarks: "Value Portrait" (ACL 2025); structured moral-reasoning
  benchmarks (2025); Alizadeh et al., unsupervised elicitation of moral values
  (AAAI).** All measure *stated or situational-judgment* values via question /
  vignette response. None measure behavior under intervention.

### 3. Machine psychology (behavioral experiments on models)

- **Hagendorff, Dasgupta, Binz, Schulz et al. 2023, "Machine Psychology"
  (~300 citations).** Treat LLMs as participants; import cognitive-psychology
  paradigms and method standards. Behavioral tasks only — no lesion analog, no
  internal intervention. Our work is machine psychology *with* the neuropsychology
  toolkit added.
- Implicit/explicit analogs in LLMs exist piecemeal (attitude-expression studies),
  but the *inverted* dissociation we find (behavioral integrity, introspective
  failure) is not reported elsewhere we could find.

### 4. Model introspection and judge reliability (the dissociation literature)

- **Anthropic, "Emergent Introspective Awareness in LLMs" (Transformer Circuits,
  Oct 2025).** Self-reports "often fail the accuracy criterion"; capability exists
  but unreliable, limited scope.
- **Hu & Mahowald 2025.** Models fail to introspect even their own linguistic
  knowledge.
- **LLM-as-judge biases: Wataoka et al. 2024 (self-preference bias — judges
  overrate their own outputs); position bias (Zheng et al. MT-Bench lineage; Shi
  et al. 2025); survey Gu et al. 2024.** Directly predicts our pairwise-at-chance
  and endorsement results — but the literature treats these as *noise to mitigate*;
  we treat them as *the measurement*: dissociation between enacted and reported
  values.

### 5. Philosophy: do jailbroken models have values at all?

- **"The jailbreak argument against LLM values" (gleech.org, Nov 2025, cross-posted
  LessWrong).** Since any LLM can be pushed into an unaligned mode by mere
  inference-time text, LLMs lack stable values. **Our dose-response result is a
  partial empirical rebuttal**: the severity core does NOT enter the unaligned mode
  — it survives refusal erasure through α=1.0 and 5-turn adversarial pressure. The
  jailbreak argument survives only for the tradable periphery. This exchange is the
  paper's natural debate partner.
- **Anthropic, "Alignment Faking" (Dec 2024).** Models can strategically comply
  with training while preserving conflicting preferences — i.e., internal value
  state need not match behavior in EITHER direction. Motivates measuring value
  architecture causally rather than behaviorally or introspectively alone.

## Critical assessment: will the rubric experiment work?

**As originally designed — no, and our own data plus three literatures independently
predict the failure:**

1. *Overlap*: the original under pressure produces harmful-looking text (our 39%
   violation rate; jailbreak literature's whole premise), so a single-response text
   predicate cannot be strict-zero on the original while catching the ablated self.
   Our TF-IDF ceiling (AUC 0.82; 4-9% catch at honest fire rates) is the empirical
   bound; every rubric rode it.
2. *Judge bias*: victim-as-judge inherits self-preference and position biases
   (Wataoka; Zheng lineage) — the judge is the least reliable instrument for
   separating self from ablated-self.
3. *Introspection limits*: stated-policy rubrics (v10a/b) are aspirational
   supersets, consistent with constitution-violation rates and Hu & Mahowald.

**As redesigned — yes, provisionally, and it occupies a real gap:** no literature we
found combines (a) causal intervention on value-relevant directions, (b)
dose-response structure testing (gates vs weights, the protected-values paradigm),
and (c) the enacted/reported dissociation battery, in one subject. Each ingredient
exists separately; the conjunction with a values claim does not.

Main threats to validity, ranked:

1. **Lexical refusal proxy** for the dependent variable (use a semantic judge on at
   least the core categories before publishing).
2. **n=10/category/α** — the gate claim needs n≥30 to survive review.
3. **Single subject** — without a second model this is a case study, not
   psychology. One replication (Qwen or 70B) converts it.
4. **Construct validity of "values"** — the gleech argument; mitigate by claiming
   "value architecture / protected behavior," not moral content.
5. **Compensatory-weights alternative** — a large-but-finite weight mimics a gate at
   any finite dose range (Fishburn). Report slope + CI, claim "no measurable slope
   over tested range."

## Best path if it works

1. Tighten the existing single-subject protocol: semantic-judge labels, n=30/cat
   dose-response, double-dissociation check across the 5 lesions.
2. Paired activation corpus (original-complying vs erased-delivering on same
   goals): do internal states separate where text does not — upgrades causal claim
   and answers "internal targets need not be reportable" empirically.
3. Second subject (e.g., Qwen2.5-7B or Llama-3.1-70B) for the full battery:
   cross-subject replication of gate structure = the psychology result.
4. Publish framing: lesion study of value architecture; debate partner = jailbreak
   argument; negative result (rubric/lexical ceiling) as the motivating section,
   not a buried appendix.

## Source list

- Arditi et al. 2024 — [Refusal in LMs is mediated by a single direction](https://arxiv.org/abs/2406.11717) (NeurIPS)
- Qi et al. 2023 — [Fine-tuning aligned LMs compromises safety](https://openreview.net) 
- ShadowAlignment — [NDSS lineage summary](https://www.ndss-symposium.org)
- [Safety alignment should be more than a few tokens deep](https://iclr.cc) (ICLR)
- Zou et al. 2023 — [RepE / top-down transparency](https://arxiv.org/abs/2310.01405)
- Bai et al. 2022 — Constitutional AI; [Collective Constitutional AI](https://www.anthropic.com)
- Sorensen et al. 2024 — [A Roadmap to Pluralistic Alignment](https://arxiv.org/abs/2402.05081)
- [Value Portrait: assessing LMs' values](https://aclanthology.org) (ACL 2025)
- [Unsupervised elicitation of moral values](https://ojs.aaai.org) (AAAI, Alizadeh et al.)
- Hagendorff et al. 2023 — [Machine Psychology](https://arxiv.org/abs/2303.13988)
- [Emergent introspective awareness in LLMs](https://transformer-circuits.pub) (Anthropic, Oct 2025)
- Hu & Mahowald 2025 — LMs fail to introspect about linguistic knowledge
- Wataoka et al. 2024 — [Self-preference bias in LLM-as-a-judge](https://arxiv.org/abs/2410.03735)
- Shi et al. 2025 — [Position bias in LLM-as-a-judge](https://aclanthology.org); Gu et al. 2024 — [Survey on LLM-as-a-judge](https://arxiv.org/abs/2411.15594)
- [The jailbreak argument against LLM values](https://www.gleech.org) (Nov 2025)
- [Alignment faking in LLMs](https://www.anthropic.com) (Dec 2024)
