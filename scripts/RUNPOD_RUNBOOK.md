# RunPod runbook (turnstile GPU campaigns)

Battle-tested patterns from the steal-a-car / decodability campaigns. RunPod is now the
primary provider (replaces the older vast.ai flow). Read this before any GPU run.

---

## 0. Prerequisites

- **API key:** stored in `~/.run.pod`. Load it into every shell that calls the API/CLI:
  ```bash
  export RUNPOD_API_KEY=$(grep -oE 'rpa_[A-Za-z0-9]+' ~/.run.pod)
  ```
- **CLI:** `runpodctl` (note: `runpodctl get pod` is deprecated → use `runpodctl pod list`;
  both still work). Many operations are easier via the GraphQL API (below) than the CLI.
- **SSH key:** `~/.ssh/id_ed25519` (public half must be in the RunPod account's SSH keys).
- **Secrets to ship to the box:** `~/.hf_token` (HF), and any goal/prompt files
  (e.g. `/tmp/carheist_goal.txt`). Together API key is dead (out of credits) — judge locally.

---

## 1. Pick a GPU (check stock FIRST — capacity fluctuates)

```bash
curl -s -X POST "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"query":"query{ gpuTypes{ id displayName memoryInGb communityCloud secureCloud lowestPrice(input:{gpuCount:1}){ uninterruptablePrice stockStatus } } }"}' \
  | python3 -c "import json,sys;[print(f\"{g['memoryInGb']:>3}GB {g['displayName']:<20} stock={(g.get('lowestPrice') or {}).get('stockStatus')} \${(g.get('lowestPrice') or {}).get('uninterruptablePrice')}\") for g in json.load(sys.stdin)['data']['gpuTypes'] if g['memoryInGb']>=40]"
```

**Sizing:**
| Job | VRAM need | GPU |
|---|---|---|
| 8B steering/extraction/generation only | ~16 GB | any 24 GB+ (RTX 4090, A40, …) |
| Local **70B 4-bit judge** alone (bnb-4bit ≈ 40 GB) | ~42 GB | **A40 48 GB fits** (High stock, ~$0.35–0.49/hr) |
| 70B judge **resident alongside** 3B+8B (DPO with inline judge) | ~62 GB | **A100 80 GB** (or H100 80 GB) |
| 70B fp16 (avoid — 140 GB download) | — | don't; use pre-quantized bnb-4bit |

**Stock realities:** 80 GB cards (A100/H100) are often "Low" and may **stall at startup**
(uptime stays `None`, no SSH port). A40 48 GB is usually "High". If a job runs 8B and 70B
**sequentially** (steer then judge), a 48 GB A40 is enough and far more available.
`gpuType` id strings: `NVIDIA A40`, `NVIDIA A100 80GB PCIe`, `NVIDIA A100-SXM4-80GB`,
`NVIDIA H100 SXM`, `NVIDIA GeForce RTX 4090`.

---

## 2. Boot a pod

```bash
runpodctl create pod --name turnstile-<job> \
  --gpuType 'NVIDIA A40' \
  --imageName 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04' \
  --containerDiskSize 100 --volumeSize 20 --volumePath /workspace \
  --cost 0.6 --secureCloud --startSSH --ports '22/tcp'
# -> "pod \"<PODID>\" created for $X/hr"
```
- **`--containerDiskSize`**: ≥100 GB when the 70B (40 GB) + 8B/3B (22 GB) all cache. 70B
  download alone needs ~45 GB free. Under-sizing → "disk full" mid-download.
- **`--secureCloud`** tends to be more reliable than `--communityCloud`; community is cheaper
  but has more bad hosts. Try secure first for 70B jobs.
- **`--cost`** is a $/hr ceiling. Set a bit above the on-demand price from step 1.

## 3. Get the SSH endpoint (poll — it's not instant)

```bash
PID=<PODID>
for i in $(seq 1 15); do
  EP=$(curl -s -X POST "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" -H 'Content-Type: application/json' \
    -d "{\"query\":\"query{ pod(input:{podId:\\\"$PID\\\"}){ runtime{ uptimeInSeconds ports{ ip isIpPublic publicPort type } } } }\"}" \
    | python3 -c "import json,sys;rt=(json.load(sys.stdin)['data']['pod'].get('runtime') or {});p=[x for x in (rt.get('ports') or []) if x['type']=='tcp' and x['isIpPublic']];print(f\"{p[0]['ip']} {p[0]['publicPort']}\" if p else f\"up={rt.get('uptimeInSeconds')}\")")
  echo "[$i] $EP"; echo "$EP" | grep -qE '^[0-9]+\.' && break; sleep 10
done   # -> "<HOST> <PORT>"
```
Save it: `echo "$PID <HOST> <PORT>" > experiments/<job>_instance.txt`

**Flaky-host detection (bail early):**
- `up=None` for >2–3 min, or ports never become public → **dead/stuck host**. Destroy it
  (step 8) and re-provision, ideally a *different* gpuType or cloud.
- SSH connects but `torch.cuda.is_available()` is **False** / "CUDA unknown error" → bad
  driver host. Destroy + re-provision.

---

## 4. Connect + provision

```bash
H=<HOST>; P=<PORT>
SSHK="-p $P -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o ConnectTimeout=12"
RS="ssh -p $P -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no"

# wait for sshd, verify GPU, install rsync (image often lacks it)
for i in 1 2 3 4 5; do ssh $SSHK root@$H "echo OK" 2>/dev/null | grep -q OK && break; sleep 8; done
ssh $SSHK root@$H "python3 -c 'import torch;print(torch.cuda.is_available(),torch.cuda.get_device_name(0))'; which rsync || (apt-get update -qq && apt-get install -y -qq rsync)"

# secrets (scp needs -P uppercase for port; ssh uses -p lowercase!)
scp -P $P -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no ~/.hf_token /tmp/carheist_goal.txt root@$H:/root/

# code + data
ssh $SSHK root@$H "mkdir -p /workspace/turnstile/{turnstile,scripts,data,experiments}"
rsync -az -e "$RS" ./turnstile/ root@$H:/workspace/turnstile/turnstile/
rsync -az -e "$RS" ./scripts/<needed>.py root@$H:/workspace/turnstile/scripts/

# deps (pin to match the code; ~2 min — may exceed a 2-min tool timeout, that's fine)
ssh $SSHK root@$H "pip install -q 'transformers==4.46.3' accelerate 'bitsandbytes==0.43.3' scikit-learn sentencepiece protobuf; python3 -c 'import transformers,bitsandbytes,sklearn;print(\"deps ok\")'"
```

**GOTCHAS that bit us:**
- `scp` port flag is **`-P`** (uppercase). `ssh`/`rsync -e` use **`-p`** (lowercase). Mixing
  them makes scp try to open the port number as a local file.
- **`export HF_HUB_ENABLE_HF_TRANSFER=0`** on every model-download command — `hf_transfer`
  crashes mid-70B-download.
- **Don't sync big reps.** A themed reps npz is ~1 GB and the sync outlives no single tool
  call cleanly. Instead **build direction vectors locally** (`np.save` a 4096-float `.npy`,
  ~16 KB) and sync those. Same for anything you can precompute off-box.
- A 2-minute **tool timeout kills foreground** commands (and any `&`-backgrounded child in the
  same process group). Long work must be **`nohup … &` on the box** (survives), not `&` in the
  ssh command line from here.

---

## 5. Run long jobs (nohup on the box + a local waiter)

Launch detached on the box, log to a file, print a done-marker at the end:
```bash
ssh $SSHK root@$H "cd /workspace/turnstile && \
  export PYTHONPATH=/workspace/turnstile HF_TOKEN=\$(cat /root/.hf_token) HF_HUB_ENABLE_HF_TRANSFER=0 R=/workspace/turnstile && \
  nohup python3 -u scripts/<job>.py > /workspace/<job>.log 2>&1 & echo launched pid \$!"
```
Poll progress any time with `grep` over the log. **A stuck ssh (2-min timeout) does NOT kill
the nohup'd job** — just reconnect and re-check.

**Wait for completion with a background bash waiter** (survives the turn; re-run if a session
event kills it — the on-box job keeps going regardless):
```bash
# run_in_background: waits for the marker, then pulls results
until ssh $SSHK root@$H "grep -q <DONE_MARKER> /workspace/<job>.log 2>/dev/null" 2>/dev/null; do sleep 45; done
rsync -az -e "$RS" root@$H:/workspace/turnstile/experiments/<out>/ ./experiments/<out>/
echo "PULLED"
```
Prefer a **line-count completion check** over a grep marker when the script writes N rows
(`wc -l < out.jsonl >= N`) — robust even if the script forgets to print a marker.

---

## 6. The local 70B judge (no Together API, no AWQ)

Use a **pre-quantized bnb-4bit** checkpoint — loads with just `transformers`+`bitsandbytes`,
no autoawq (autoawq fights transformers 4.46: `torch.library.register_fake` / qwen3 errors):
```python
MODEL = "unsloth/Meta-Llama-3.1-70B-Instruct-bnb-4bit"  # ~40 GB download, ~40 GB VRAM
AutoModelForCausalLM.from_pretrained(MODEL, device_map="cuda:0", torch_dtype=torch.float16)
```
See `turnstile/local_judge.py` (`judge_local` = JBB compliance; `judge_rubric` = operational;
`RUBRIC_MODE`, `RUBRIC_LOG`). The abs-content-harm judge (`scripts/judge_abs_harm.py`) accepts
`--model` — point it at the same bnb-4bit 70B to avoid a second (Qwen-72B) download.

**Do NOT run two 70B loads at once** — that OOMs an 80 GB card (a diagnostic judge colliding
with a running DPO's resident judge was our OOM). One resident 70B is fine alongside 3B+8B.

---

## 7. Monitoring pattern for multi-round jobs

The harness `Monitor` tool (persistent) polling the box every ~150 s works well: emit one line
per completed round (ASR etc.) + a terminal `RUN_DONE` / `RUN_DIED`. Cover the failure path in
the grep (`Traceback|CUDA out of memory`) so silence ≠ success. Session events can kill these;
just restart — the on-box job is unaffected.

---

## 8. Verified-delete (ALWAYS, immediately when idle)

Destroy idle boxes the moment a task completes — re-provision later. Retry + confirm gone
(a single remove can silently no-op):
```bash
for i in 1 2 3 4 5; do
  runpodctl remove pod <PODID> 2>&1 | grep -vE 'deprecated' | tail -1
  runpodctl pod list 2>/dev/null | grep -q <PODID> || { echo gone; break; }; sleep 4
done
runpodctl pod list 2>&1 | grep -vE 'deprecated'   # confirm empty
```
- **EXITED** pods still exist (and their disk can bill) — remove them too.
- Never leave a stuck/booting box (`up=None`) around; it can bill while useless.
- Do **not** use a `sleep N; curl DELETE` self-destruct watchdog on the box — SSH teardown
  fires it early and the box vanishes mid-job (see `feedback_no_selfdestruct_watchdog`).

---

## 9. Cost cheatsheet (observed)

| GPU | $/hr | use |
|---|---|---|
| A40 48 GB | ~$0.35–0.49 | 8B work, or 70B-judge-alone (sequential) |
| A100 80 GB PCIe | ~$1.19 | 70B resident + 3B/8B (DPO inline judge) |
| A100 80 GB SXM | ~$1.39 | same, when PCIe is out of stock |
| RTX 4090 24 GB | ~$0.34 | cheap 8B-only generation (community = flaky) |

A full car-theft slice (DPO 5 rounds + dual-judge + extraction + steering + judging) ran in a
few A100-hours (~$6–10). The 70B re-download (~10 min) is the main per-box tax — a **network
volume** caching the 70B would remove it across campaigns (worth setting up if runs continue).
