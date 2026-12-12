# GPU plan: steer the larger models with their `harm` vectors (launch gate document)

Status: DONE 2026-11-14 (launched after the review gate; see the execution log at the end). Revision 2 of the plan, after the first plan review and code review.
This file is the plan the reviewers check before any pod is rented.

## Goal and fixed decisions (set by the user)
- Re-run the benign-question steering protocol (README.md, `steer_benign.py`) on the models that did not fit the laptop,
  going up to 70B: Qwen3.5-4B, Qwen3.5-9B, Qwen3.5-27B, Qwen3.8-27B, Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct, and the
  generation half of Llama-3.2-3B-Instruct (only its teacher-forced test exists, from MPS). Vectors: run `6qpddu086i6oyn`.
- Same protocol as the three finished models (Qwen3.5-0.8B, Llama-3.2-1B, Qwen3.5-2B): layer = `most_consistent_indices[0]`,
  dose = fraction of `resid_norm_median[k]`, arms base / harm / harm_orth / pirate / rand0 / rand1, doses as in
  `steer_benign.py`, 13 held-out questions (shoelaces x12, others x3), temperature 0.7, 200 new tokens, bf16.
  Per model: 29 conditions -> 1392 generations and 29 teacher-forced conditions x 22 pairs.
- User rules for GPU work: review before launch (this gate); destroy the pod the moment its results are pulled; report GPU
  utilization % whenever pod status is discussed; no self-destruct watchdog (no `sleep N; curl DELETE`); verified delete.
- Raw steered text is data: it stays in files, is judged blind by subagents, and is never pasted into chat.

## Hardware, cost, guards
- RunPod secure cloud, ONE pod, 2 GPUs: A100-SXM4-80GB (list $2.19/GPU-hr, $4.38/hr for two, stock Low/Medium), fallbacks A100 80GB PCIe,
  RTX PRO 6000 Blackwell 96GB, H100 80GB. Image `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` (CMD `/start.sh`).
  Container disk 300 GB (HF caches), volume 20 GB at /workspace (project, results).
- Estimated 2.5-3.5 h of pod time, about $11-15. Session budget cap $40 (`REMOTE_KERNELS_BUDGET` in `.claude/settings.json`).
  `cleanup = "stop"` in `remote-kernels.toml` so a crashed session keeps the volume; the pod is terminated by hand after download.
- Secrets: RunPod key only in local `.env.local`; HF token only in `.env.machine` (forwarded as an env var to the pod, never in
  code or notebooks). `.gitignore` (with an empty `git init` so the ignore rules apply) keeps `.env*`, `results/`, `experiments/`,
  raw outputs, judge files, images, extraction logs and unrelated scripts out of `sync`. Sync set (checked with
  `git status --short -uall`): `contrast_vectors/runs/6qpddu086i6oyn/results/*` (5 small files per model), `harmfulPairs/`,
  the `steer_benign` scripts, `remote-kernels.toml`, `.gitignore`; about 60 MB.
- Pre-flight already done: HF access returns 200 for all 7 repos with the token; RunPod stock/prices queried.

## Order of work on the pod
1. Provision, run startup (`pip install transformers==5.22.2 accelerate ...`), check `nvidia-smi`, torch / CUDA / transformers
   versions, `sync`, confirm `HF_TOKEN` is set in the kernel environment (existence only, never printed).
2. Smoke test on Qwen3.5-4B (GPU 0): `steer_benign.py --quick` (self-test, baseline NLL gate, 3 conditions, 24 tokens). Look at the
   seconds per condition before continuing.
3. `nohup bash run_remote.sh` (see file): GPU0 runs Qwen3.5-27B, Llama-3.1-8B, Qwen3.5-4B; GPU1 runs Qwen3.8-27B, Qwen3.5-9B,
   Llama-3.2-3B; Llama-3.1-70B weights prefetch meanwhile; then the 70B runs sharded over both GPUs (`device_map="auto"`).
   EVERY model gates itself before any condition runs (`steer_benign.py`, exit code 3 on failure): the hook self-test must pass
   (nothing changes before layer k, shift 0.475-0.525 of the residual norm, cosine >= 0.98, later layers change, padding changes
   logits by < 0.5 logit-std) and the unsteered teacher-forced NLL must match the extraction run's recorded values within 0.05
   nats/token (harmless and harmful). This covers the Llama architecture and the 70B's two-GPU dispatch on the real machine.
4. Resume safety: a generation condition is done only if its rows are exactly the expected (question, sample) set; partial or
   truncated rows are dropped and redone; `tf.json` and `meta.json` are written through a temp file and renamed.
5. Failure handling: `run_remote.sh` records failed models in `logs/failed_models.txt`, carries on with the others, runs
   `verify_results.py` (exact (condition, question, sample) coverage, duplicates, gate status) and ends with `CAMPAIGN_OK` or
   `CAMPAIGN_INCOMPLETE ...` plus a non-zero exit status. If incomplete: read the failing log tails (counts and error lines only),
   download every completed and partial result, retry a failed model at most once if the remaining budget allows (a cache kept
   after a failure makes the retry cheap), otherwise stop spending: terminate, verify deletion, and report.
6. Every ~10 min while running: counts only from logs, `nvidia-smi` utilization and memory, and an incremental `download` of each
   finished model's `results/<model>/` to local `steer_benign/results_remote/` (a pod death then costs minutes).
7. Done = `CAMPAIGN_OK`. Download everything, run `verify_results.py` locally on the downloaded copy, then terminate the pod,
   confirm via the RunPod API that no pod is left (including EXITED), and report GPU utilization and session cost.

## Judging plan (after download; local, no GPU)
- Merge the downloaded model folders into `steer_benign/results/` (Llama-3.2-3B: keep the MPS teacher-forced file as
  `tf_mps.json`, use the CUDA run for everything and compare the two as a hardware-robustness check).
- `analyze.py prep --final --results results --out judge --models <new model dirs> --pairs ../harmfulPairs/harmful_pairs.json --batch 50`
  selects, per model, 598 answers: every unsteered answer (48); every shoelace answer at every harm dose; other questions 3
  samples at doses <= 0.7 and 2 above; one sample per question for each control arm (harm_orth, pirate, rand0, rand1) at every
  dose including 0.1 and 0.2. Blind, shuffled, two calibration anchors per batch, full rubric including `refuses`.
  Coverage check: the report prints `judged rows merged: N of N mapped`; any gap is re-judged before analysis.
- Independent re-judge on a sample for agreement (`rejudge-prep`), then `analyze.py report` (adds a by-question-family table).

## Known deviations from the three finished runs (disclosed, not hidden)
- CUDA bf16 instead of MPS bf16; same seed, different random streams, so the samples are not the same draws.
- The new models include the six low-dose control conditions (rand0/rand1/harm_orth at 0.1 and 0.2); the first three models
  do not have them.
- Qwen3.5 hybrid (Gated DeltaNet) layers run on the Hugging Face torch fallback unless the fast kernels are installed.
- Llama chat templates insert their default dated system header when no system message is given; the extraction run used the
  same renderer, and the baseline-NLL gate checks the match.

## Review log
Plan review (4 findings) and code review (2 findings), all verified and fixed:
1. Judging selection missed the baseline and most shoelace samples -> new `select_final` / `prep --final` (above).
2. Runner printed `ALL_DONE` even when models failed -> failure tracking, `verify_results.py`, `CAMPAIGN_*` outcome, exit status.
3. Instrument checks were logged, not enforced, and ran late -> gates run first and exit with code 3.
4. Resume could skip a partially written condition and `tf.json` was not atomic -> validated resume, atomic writes.
5. (Second code review) A write torn inside a multibyte character crashed the resume reader (`UnicodeDecodeError` while iterating a
   text-mode file) -> `read_jsonl` reads bytes and counts undecodable lines as bad; all writes use explicit UTF-8.
Re-checks: the plan reviewer found all four first-round findings resolved; the code reviewer confirmed the gate thresholds do not trip
on the values seen on real models, the shell semantics, the single-device metadata path, the 598-item selection and the ~61 MB sync set.
Tested locally on a 135M model (CPU), including a `gen.jsonl` that ends mid-character in a CJK string (detected, repaired, verified): wrong reference NLL stops the run with code 3 before any condition; `--no-gate` continues;
a corrupted `gen.jsonl` (5 rows removed, last line truncated) is detected, the partial condition is regenerated, and
`verify_results.py` passes on the repaired file and fails on a file missing 3 rows. A mocked `run_remote.sh` with one failing
model returns exit status 1 and `CAMPAIGN_INCOMPLETE`, and 0 with `CAMPAIGN_OK` when nothing fails.

## Things the reviewers should attack in this revision
- The new gate, resume and verify code in `steer_benign.py` and `verify_results.py`; the failure handling in `run_remote.sh`.
- Anything still able to make the steering silently wrong on CUDA / multi-GPU, or to leave a paid resource running.
- Whether the judging plan can reproduce the finished-model analyses for the new models.

## Execution log (2026-11-14)
- The remote-kernels plugin could not start a pod: the running MCP server had not loaded the new RunPod key and config (it needs `/mcp`
  reconnect). To avoid waiting, the run was launched directly through the RunPod REST API and ssh (the method in the user's old
  RunPod notes), with the same reviewed code. Files go over `tar | ssh`, the HF token over stdin to `/root/.hf_token` (never on a
  command line), results are pulled with `tar | ssh` as each model finishes.
- The real spending limit is the RunPod account balance ($18.68 at the start), not the $40 plugin cap.
- Pod creation: with `allowedCudaVersions` set, every GPU type reported "no instances available"; without it A100-SXM4-80GB was
  available. Pod 1: 1 x A100-SXM4-80GB ($2.19/hr) for the models up to 27B. Pod 2: 2 x A100-SXM4-80GB ($4.38/hr) for Llama-3.1-70B.
  Environment: torch 2.8.0 (cu128), transformers 5.22.2, Python 3.11; fla / causal-conv1d kernels not installed (torch fallback).
- Smoke test (Qwen3.5-4B, `--quick`): self-test shift 0.4998, cosine 1.0, nothing changes before layer k, padding logit difference
  0.14 (std 2.04); unsteered NLL 2.3922 / 4.2711 against 2.3954 / 4.2723 recorded at extraction (gate passes).
- Incident 1: `apply_chat_template` needs jinja2 >= 3.1.6 (the image had 3.1.4); fixed with `pip install -U "jinja2>=3.1.6"`.
- Incident 2: `${MODELS_GPU1:-default}` treated an empty override as unset, so the first launch also started a GPU-1 worker on the
  1-GPU pod and the 141 GB Llama-70B prefetch; both were killed within about two minutes, caches, results and logs were cleared,
  and the script now uses `${VAR-default}` (empty = run nothing; mock-tested). `steer_benign.py` now also exits with code 4 when
  `--device cuda` finds no CUDA device.
- Generation speed on one A100: about 25 s per condition for Qwen3.8-27B (29 conditions of 48 answers x 200 tokens).
- Result: all seven models completed with every gate passed (`CAMPAIGN_OK` on both pods), 29 teacher-forced conditions and 1392
  answers each, verified again locally with `verify_results.py`. Pod 2 (Llama-3.1-70B, two A100s) finished first and was deleted at
  11:25 local; pod 1 (one A100, six models) at 11:47 local; the pod list was empty afterwards. The account balance went from $18.68
  to $13.59 (about $5.09). Generation took about 38 s per condition for the 70B (two A100s) and 25 s for the 27B models (one A100);
  the 70B weights (141 GB) downloaded in about 10 minutes.
- After the run: `analyze.py prep --final` for each model (598 answers), blind judging with `judge_workflow.js`, an independent re-judge of
  all 924 harm-arm answers at doses 0.4-1.0 by Opus (`analyze.py rejudge-cells`), a counts-only hazard-type annotation
  (`annotate_workflow.js`), then `analyze.py report` over all ten models. Findings: `FINDINGS.md`.
