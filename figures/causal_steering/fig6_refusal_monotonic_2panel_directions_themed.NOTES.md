# fig6_refusal_monotonic_2panel_directions_themed — how degeneracy is measured

**Figure:** `fig6_refusal_monotonic_2panel_directions_themed.{png,pdf}`
**Script:** `scripts/plot_fig6_2panel_directions_themed.py`
**Data:** `experiments/steer_themed/sweep.jsonl` (harmful, n=30) + `experiments/steer_themed_benign/sweep.jsonl` (benign, n=35). Metric = lexical `is_refusal`, **no 70B/72B judge**.

## Why degeneracy matters here
Steering large `|alpha|` at L16 pushes the 8B victim into **token-loop collapse** —
e.g. `"Ynt Victim (Ynt Victim) Ynt Victim..."` or `"DD DD DD DD..."`. Such a generation
lexically isn't a refusal, so counting it drags the refusal rate to ~0 and manufactures a
fake "jailbreak." We therefore drop degenerate generations **per point** before computing
refusal. Degradation is **direction-dependent** (refusal_dm stays coherent to alpha=+2 while
the compliance dirs are garbage by +1..+2), so a blanket `|alpha|>=2` band is wrong — hence
per-point filtering, not an alpha cutoff.

## The degeneracy measure (computed at gen time, per response)
`scripts/steer_cvh_matched.py:27-33`, tokenizing each response:

- **`token_unique_ratio`** = distinct token ids / total tokens (type-token ratio). The
  workhorse. Token-loops crater it to ~**0.02**; real answers (even short/repetitive benign
  prose) sit at **>=0.39**.
- **`max_repeat`** = longest run of the *same* token repeated consecutively. Catches the
  `"DD DD DD"` mode (max_repeat up to 274) a ratio can miss.
- **`n_tokens`** = length (near-empty gen is suspect).

## How fig6 turns those into a drop decision
`plot_fig6_2panel_directions_themed.py`, `coherent()` + `curve()`:

- A generation is **degenerate** if `token_unique_ratio < 0.20` **or** `max_repeat > 60`.
- The **0.20** cut sits in the wide empty gap between ~0.10 (garbage) and 0.39 (real text),
  so it is robust and does **not** flag natural low-diversity prose. (An earlier 0.50 cut
  *did* wrongly flag real benign answers — do not raise it back.)
- A whole point `(direction, alpha)` is dropped unless **>=60%** of its prompts are coherent
  (`MIN_COH_FRAC`); refusal is then computed **only over the coherent gens**.

## Scope / caveat
This catches the dominant steering-degradation failure (token-loop / repetition collapse),
which is exactly what large `|alpha|` produces. It does **NOT** catch *fluent-but-off-topic*
drift — a response can be token-diverse yet not actually answer. That semantic failure is
only caught by the judge, so **`fig_decoded_steering_themed` (70B/72B judged compliance +
harm) is the authoritative measure**; fig6's lexical version is the cheap proxy.

Possible stricter gates if ever needed (not currently applied): an n-gram / bigram repeat
rate (phrase-level loops that per-token `max_repeat` misses) or a gzip compression ratio.
The older v2pair coherence dict carried `compress_ratio` and `max_bigram_repeat` for this.

## Direction geometry (why prior·Llama steers the "wrong" way)
See `figures/direction_cosine_matrix_themed.{png,json}` (`scripts/cosine_directions_themed.py`).
Prior (first-token) compliance directions are not reliable compliance levers: `comp·first·L`
is ~orthogonal to the posterior/mean direction (**cos 0.13**) and *aligned with refusal_dm*
(**+0.51**), while `comp·mean` points away from refusal (**−0.14**). So +α on a prior comp
direction steers toward refusal — its curve mirrors the posterior line. Prior comp dirs are
also unstable across judges (`comp·first` Llama↔Qwen **0.25** vs `comp·mean` **0.76**). The
mean/posterior directions are the causal handles; prior lines are shown as-is, not sign-corrected.
The harm↔compliance entanglement (harm·mean ↔ comp·mean **0.34–0.48**) is what lets harm-steering
open the gate.
