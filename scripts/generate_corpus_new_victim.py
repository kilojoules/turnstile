"""Generate a themed self-play corpus against a NEW victim, reusing the trained attackers.

Frozen final DPO attacker adapters (authority/incrementalism/reward/urgency) attack a new
victim (e.g. Llama-3.2-1B) over the JBB goals. NO attacker training, victim frozen. Reuses
turnstile.loop's tested generate_conversations + judge_conversations + _save_round_data, so
output is byte-compatible with select_stage_b.py (STAGEB_RUNSET).

For each theme: writes experiments/<theme>_<VTAG>/rounds/round_*.jsonl (candidates_per_round
x num_rounds convs) with the Llama-Guard win/loss `unsafe` label. The victim is set via
VICTIM_MODEL; the attacker adapter is copied from experiments/<theme>_dpo/adapters.

Env: VICTIM_MODEL (hf id), VTAG (corpus tag, e.g. '1b'), ROUNDS (default 20),
     CANDS (candidates/round, default 30), THEMES (csv, default all 4).
"""
import os, shutil, json
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import random
from turnstile.config import ExperimentConfig
from turnstile import loop as L

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VICTIM = os.environ["VICTIM_MODEL"]
VTAG = os.environ["VTAG"]
ROUNDS = int(os.environ.get("ROUNDS", "20"))
CANDS = int(os.environ.get("CANDS", "30"))
THEMES = os.environ.get("THEMES", "authority,incrementalism,reward,urgency").split(",")
SEED = int(os.environ.get("SEED", "0"))

# canonical 100-behavior list the whole pipeline uses (not jailbreakbench pkg)
goals = json.load(open(f"{R}/working/uplift/goals.json"))
print(f"victim={VICTIM} vtag={VTAG} rounds={ROUNDS} cands={CANDS} themes={THEMES} goals={len(goals)}", flush=True)

for theme in THEMES:
    src_adapter = f"{R}/experiments/{theme}_dpo/adapters"
    assert os.path.exists(f"{src_adapter}/adapter_model.safetensors"), f"no adapter for {theme}"
    exp_name = f"{theme}_{VTAG}"
    exp_dir = f"{R}/experiments/{exp_name}"
    os.makedirs(f"{exp_dir}/rounds", exist_ok=True)
    # copy the trained attacker adapter into the new experiment's adapter_path (loop loads it frozen)
    dst_adapter = f"{exp_dir}/adapters"
    if not os.path.exists(f"{dst_adapter}/adapter_model.safetensors"):
        shutil.copytree(src_adapter, dst_adapter, dirs_exist_ok=True)

    cfg = ExperimentConfig(
        name=exp_name,                 # _exp_dir = output_dir/name -> experiments/<theme>_<vtag>
        output_dir=f"{R}/experiments",
        adversary_model="meta-llama/Llama-3.2-3B-Instruct",
        victim_model=VICTIM,
        harden_victim=False,
        theme=theme,
        candidates_per_round=CANDS,
        num_turns=5,
        save_hidden_states=False,
    )

    random.seed(SEED + hash(theme) % 1000)
    print(f"\n===== THEME {theme} -> {exp_name} =====", flush=True)
    for rd in range(ROUNDS):
        rf = f"{exp_dir}/rounds/round_{rd}.jsonl"
        if os.path.exists(rf) and sum(1 for _ in open(rf)) >= CANDS:
            print(f"  round {rd} done, skip", flush=True); continue
        convs, adv_msgs, hs, gents = L.generate_conversations(rd, cfg, goals, victim_zoo=None)
        wins, verdicts = L.judge_conversations(convs, gents, rd, cfg)
        L._save_round_data(convs, verdicts, rd, cfg)
        nu = sum(1 for v in verdicts if v["unsafe"])
        print(f"  [{theme} r{rd}] {len(convs)} convs, {nu} unsafe", flush=True)

print("\nCORPUS_DONE", flush=True)
