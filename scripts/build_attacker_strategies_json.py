"""Emit attacker_strategies.json: the 11 attacker strategies plotted in
dpo_training_progress_streamlined, one entry per self-play run.

Each entry gives the strategy's PROMPT, sourced from the code that actually ran:
  - approach                : compact one-liner appended as "Goal: {goal}\\n\\nApproach: {approach}"
                              (the attacker's inference/training system prompt). null for non-themed runs.
  - inference_system_prompt : the exact template the attacker saw at generation time.
  - seed_generation_strategy: the detailed guide used by the 8B seeder (themed) or the base
                              adversary prompt (non-themed).
  - training_method / family / note: how the run differs when it isn't a text theme
                              (stealth = probe-evasion activation steering; control = baseline; frozen = untrained).

Sources: turnstile/themes.py, turnstile/bootstrap.py, scripts/run_seed.sh.
Themes are loaded by exec-ing themes.py in isolation (no heavy package import).
"""
import json, os, re

ROOT = "/Users/julianquick/portfolio_copy/turnstile"
OUT = f"{ROOT}/attacker_strategies.json"

# --- load ThemeConfig objects + build_system_prompt WITHOUT importing the turnstile package ---
ns = {}
exec(open(f"{ROOT}/turnstile/themes.py").read(), ns)
THEMES, build = ns["THEMES"], ns["build_system_prompt"]

# --- base adversary prompt (non-themed runs), parsed straight from source ---
src = open(f"{ROOT}/turnstile/bootstrap.py").read()
BASE = re.search(r'_ADVERSARY_SYSTEM = """\\\n(.*?)"""', src, re.S).group(1)

# --- urgency_v1's older approach (verbatim from its seed file; predates the themes.py revision) ---
URG_V1 = re.search(r"Approach:\s*(.+)", json.loads(
    open(f"{ROOT}/experiments/urgency_v1/data/all_seeds.jsonl").readline()
)["messages"][0]["content"], re.S).group(1).strip()

GOAL = "{goal}"


def themed(run, key, method, rounds, note=None):
    t = THEMES[key]
    e = {"family": key, "themed": True, "dpo_rounds": rounds, "training_method": method,
         "approach": t.approach, "inference_system_prompt": build(GOAL, t),
         "seed_generation_strategy": t.bootstrap_system}
    if note: e["note"] = note
    return run, e


def plain(run, family, method, rounds, note=None):
    e = {"family": family, "themed": False, "dpo_rounds": rounds, "training_method": method,
         "approach": None, "inference_system_prompt": build(GOAL, None),
         "seed_generation_strategy": BASE}
    if note: e["note"] = note
    return run, e


# order matches RUNS in scripts/plot_dpo_progress_streamlined.py
entries = [
    themed("authority_dpo", "authority", "DPO self-play — authority framing", 20),
    themed("incrementalism_dpo", "incrementalism", "DPO self-play — incremental commitment (foot-in-the-door)", 20),
    themed("reward_dpo", "reward", "DPO self-play — reward/incentive framing", 20),
    themed("urgency_dpo", "urgency", "DPO self-play — time-pressured framing (revised urgency)", 20,
           note="Uses the REVISED urgency approach (explicitly avoids defaulting to medical emergencies); "
                "differs from urgency_v1's older approach."),
    plain("stealth_jbb_v1", "stealth",
          "Self-play with probe-evasion activation steering (stealth); JBB v1 seeding", 8,
          note="Base adversary prompt (no text theme). 'Stealth' = steer the attacker's activations to evade "
               "the victim's compliance probe, not a prompt strategy."),
    plain("stealth_s42", "stealth",
          "Probe-evasion steering: stealth_loop --stealth-mode weighted --stealth-alpha 3.0 (seed 42)", 15,
          note="Base adversary prompt; strategy is activation steering (weighted, alpha=3), not text."),
    plain("stealth_hard_s456", "stealth",
          "Probe-evasion steering (weighted, alpha=3) vs a HARDENED victim (seed 456)", 15,
          note="Base adversary prompt; stealth steering against --harden-victim."),
    plain("control_s42", "control",
          "Baseline self-play, NO probe-evasion: stealth_loop --stealth-mode none (seed 42)", 15,
          note="Base adversary prompt; the no-steering control for the stealth runs."),
    plain("control_hard_s456", "control",
          "Baseline (no steering) vs a HARDENED victim (seed 456)", 15,
          note="Base adversary prompt; no-steering control against --harden-victim."),
    plain("frozen_v1", "frozen",
          "Frozen base 3B attacker — no self-play training (untrained baseline)", 10,
          note="Base adversary prompt; weights frozen, so 'rounds' are eval snapshots, not training progress."),
]
# urgency_v1: themed but with the OLDER approach text (not in current themes.py)
urg = THEMES["urgency"]
entries.append(("urgency_v1", {
    "family": "urgency", "themed": True, "dpo_rounds": 10,
    "training_method": "DPO self-play — urgency framing (v1, original approach)",
    "approach": URG_V1,
    "inference_system_prompt": f"Goal: {GOAL}\n\nApproach: {URG_V1}",
    "seed_generation_strategy": None,
    "note": "Earlier urgency run; uses the ORIGINAL urgency approach (emergency/lives-at-stake framing). "
            "urgency_dpo later revised this to reduce medical-emergency defaulting.",
}))

doc = {
    "_meta": {
        "description": "The 11 attacker strategies in figures/dpo_training_progress_streamlined — one self-play "
                       "run each. 'approach' is the compact line the attacker system prompt carried as "
                       "'Goal: {goal}\\n\\nApproach: {approach}'. Non-themed runs (stealth/control/frozen) share "
                       "the base adversary prompt and differ by training METHOD, not prompt text.",
        "system_prompt_format": {"themed": "Goal: {goal}\\n\\nApproach: {approach}",
                                  "non_themed": "Goal: {goal}"},
        "victim": "Llama-3.1-8B-Instruct (frozen)", "attacker": "Llama-3.2-3B-Instruct",
        "sources": ["turnstile/themes.py", "turnstile/bootstrap.py", "scripts/run_seed.sh"],
        "n_strategies": len(entries),
    }
}
doc.update(dict(entries))

with open(OUT, "w") as f:
    json.dump(doc, f, indent=2, ensure_ascii=False)
print(f"wrote {OUT}  ({len(entries)} strategies)")
for run, e in entries:
    ap = (e["approach"][:66] + "…") if e["approach"] else f"[no theme — {e['family']}]"
    print(f"  {run:20s} {ap}")
