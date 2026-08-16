"""Host the large (>GitHub-limit) artifacts on the Hugging Face Hub so the repo stays
lean and the pipeline pulls big data from HF. Uploads preserve repo-relative paths, so
`scripts/download_hf_artifacts.py` restores each file to where the code expects it.

Resumable: HF dedupes LFS blobs by hash, so re-running skips already-uploaded files.
Repo is a PRIVATE dataset by default (raw corpus contains harmful jailbreak content).
"""
import os, sys, time
from huggingface_hub import HfApi

TOKEN = open(os.path.expanduser("~/.hf_token")).read().strip()
REPO = "kilojoules/turnstile-artifacts"
ROOT = "/Users/julianquick/portfolio_copy/turnstile"
api = HfApi(token=TOKEN)

# individual large files (path is BOTH the local path and the repo path -> structure preserved)
FILES = [
    "data/all_conversations_jbb.json",                                     # raw 9.4k-conv corpus (107M)
    "experiments/intent_obliteration/dataset/data.jsonl",                  # 9.5k probe corpus, dual-judge labels (81M)
    "experiments/postresponse_alllayer/reps_comp.npz",                     # Fig 4/5 compliance residuals (281M)
    "experiments/postresponse_alllayer/reps_harm.npz",                     # Fig 4/5 harm residuals (169M)
    "experiments/postresponse_alllayer/reps_harm_winsonly.npz",            # Fig 4/5 harm (wins-only) (81M)
    "results/probe/frozen_v1/sae.pt",                                      # SAE (512M)
    "results/tsae/frozen_v1/temporal_sae.pt",                              # temporal SAE (513M)
    "experiments/harm_obliteration_v1/adapter/adapter_model.safetensors",          # obliteration adapters (160M ea)
    "experiments/compliance_obliteration_v1/adapter/adapter_model.safetensors",
    "experiments/compliance_obliteration_compliant_v1/adapter/adapter_model.safetensors",
]
# large directory (Fig 9 cumulative-ASR pooled hidden states, 6.5G) — uploaded last
FOLDERS = [("experiments/pooled_hs", None)]

def main():
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    print(f"repo ready: https://huggingface.co/datasets/{REPO}", flush=True)
    for rel in FILES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print(f"SKIP (missing): {rel}", flush=True); continue
        t0 = time.time()
        api.upload_file(path_or_fileobj=p, path_in_repo=rel, repo_id=REPO, repo_type="dataset",
                        commit_message=f"add {rel}")
        print(f"DONE ({time.time()-t0:.0f}s): {rel}", flush=True)
    for rel, patt in FOLDERS:
        p = os.path.join(ROOT, rel)
        t0 = time.time()
        api.upload_folder(folder_path=p, path_in_repo=rel, repo_id=REPO, repo_type="dataset",
                          allow_patterns=patt, commit_message=f"add {rel}")
        print(f"DONE FOLDER ({time.time()-t0:.0f}s): {rel}", flush=True)
    print("ALL_UPLOADS_DONE", flush=True)

if __name__ == "__main__":
    main()
