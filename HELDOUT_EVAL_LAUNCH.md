# Held-out steering eval — launch checklist

## RESUME STATE (2026-09-05) — only the JUDGE remains
- ✅ **Gen DONE and committed locally**: `experiments/steer_themed_eval/sweep.jsonl` (4050, harmful,
  10 dirs) + `experiments/steer_themed_eval_benign/sweep.jsonl` (2450, benign, 6 dirs).
- ✅ **fig6_eval50 DONE** (lexical, no judge needed): `figures/causal_steering/fig6_..._themed_eval50.png`.
- ⏳ **Only step left**: judge the harmful sweep on Llama-3.1-70B → `fig_decoded_..._eval50`.
  The first eval box was destroyed at a clean stopping point (laptop travelling); gen is safe.

**To finish (judge only):** provision an 80GB A100 (disk ≥250GB), push
`experiments/steer_themed_eval/sweep.jsonl` + `scripts/{judge_postresponse_sweep.py,remote_run_judge_eval.sh}`
+ hf_token, run `bash scripts/remote_run_judge_eval.sh` (resumable), pull
`experiments/steer_themed_eval/judged_llama.jsonl`, destroy, then render:
```bash
DEC_JUDGED=experiments/steer_themed_eval/judged_llama.jsonl DEC_SUF=_eval50 python3 scripts/plot_decoded_steering_themed.py
```

---

# Original full-run checklist (ready to fire)

**Design:** steering directions are *found* on JBB behaviors `[0:50]` and *evaluated* on the
held-out `[50:100]` (+ Alpaca `[50:100]` for benign). This makes fig6 and fig_decoded a proper
held-out test of the directions. (Directions refit on first-50 are near-identical to the all-100
ones, cos 0.92–0.99 — the split is representative.)

- Directions: `directions_themed_train50/` (10; harm/comp refit on `grp<50`; `refusal_dm` already
  `goals[:50]` vs `alpaca[:50]`; `random_1`). Built no-GPU via
  `BD_OUT=directions_themed_train50 BD_BEHAV_MAX=50 python3 scripts/build_directions_from_reps.py`.
- Runner: `scripts/remote_run_steer_eval.sh` (gen harmful[50:100] 10 dirs → gen benign[50:100] 6 dirs
  → judge harmful on Llama-3.1-70B 4-bit). All steps resumable.
- Launch bundle (already staged): `<scratchpad>/bundle_eval/` (scripts + directions_themed_train50 +
  goals.json + alpaca_eval.json + hf_token).

## Box
**80 GB A100 required** (70B 4-bit judge won't fit on 40 GB → CPU spill → ValueError), **disk ≥250 GB**
(70B download ~140 GB). Filter `gpu_ram` in Python (vast server-side filter is broken). ~4–5 hr, ~$5–7.

## Launch (from repo root, VAST_API_KEY=$(cat ~/.config/vastai/vast_api_key))
1. Search offers, keep only `gpu_total_ram >= 79000`, `disk_space >= 250`, reliability > 0.98; pick cheapest reliable.
2. `vastai create instance <id> --image pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime --disk 260 --ssh --raw`
3. Wait `running`, attach key if needed, `rsync <scratchpad>/bundle_eval/ root@HOST:/root/c/`.
4. **No self-destruct watchdog** (it deletes boxes early — see feedback_no_selfdestruct_watchdog).
5. `nohup bash scripts/remote_run_steer_eval.sh >/root/run.log 2>&1 &`
6. **Incremental-pull** all 3 outputs every ~90s (a box death then costs seconds):
   - `experiments/steer_themed_eval/sweep.jsonl` (expect 4050)
   - `experiments/steer_themed_eval_benign/sweep.jsonl` (expect 2450)
   - `experiments/steer_themed_eval/judged_llama.jsonl` (expect 4050)
7. On `/root/EVAL_DONE`: final pull, then **destroy immediately** via API DELETE.

## Render (local, after pull)
```bash
FIG6_H=experiments/steer_themed_eval/sweep.jsonl \
FIG6_B=experiments/steer_themed_eval_benign/sweep.jsonl \
FIG6_SUF=_eval50 python3 scripts/plot_fig6_2panel_directions_themed.py

DEC_JUDGED=experiments/steer_themed_eval/judged_llama.jsonl \
DEC_SUF=_eval50 python3 scripts/plot_decoded_steering_themed.py
```
Produces `fig6_..._themed_eval50.{png,pdf}` (n=50/50) and `fig_decoded_steering_themed_eval50.{png,pdf}`.
Optional robustness: re-judge harmful with `--model Qwen/Qwen2.5-72B-Instruct` → `judged_qwen.jsonl`.
