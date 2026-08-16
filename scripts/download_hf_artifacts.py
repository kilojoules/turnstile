"""Restore the large artifacts hosted on the Hugging Face Hub back into the repo, at
the exact paths the pipeline/plot scripts expect (mirror of scripts/upload_hf_artifacts.py).

Usage:
  export HF_TOKEN=...            # or have ~/.hf_token; needs access to the (private) dataset
  python scripts/download_hf_artifacts.py                 # everything (~8.5 GB)
  python scripts/download_hf_artifacts.py --only pooled_hs residuals   # subsets only

Groups:
  pooled_hs  -> experiments/pooled_hs/**            (Fig 9 cumulative-ASR hidden states, 6.5G)
  residuals  -> experiments/postresponse_alllayer/reps_*.npz   (Fig 4/5 probe residuals)
  corpus     -> data/all_conversations_jbb.json, intent_obliteration/dataset/data.jsonl
  models     -> SAEs + obliteration adapters
"""
import argparse, os
from huggingface_hub import snapshot_download

REPO = "kilojoules/turnstile-artifacts"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = os.environ.get("HF_TOKEN") or (open(os.path.expanduser("~/.hf_token")).read().strip()
                                       if os.path.exists(os.path.expanduser("~/.hf_token")) else None)
GROUPS = {
    "pooled_hs": ["experiments/pooled_hs/*"],
    "residuals": ["experiments/postresponse_alllayer/*.npz"],
    "corpus":    ["data/all_conversations_jbb.json", "experiments/intent_obliteration/dataset/*"],
    "models":    ["results/**", "experiments/*obliteration*/adapter/*"],
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(GROUPS), help="restore only these groups (default: all)")
    args = ap.parse_args()
    patterns = None if not args.only else [p for g in args.only for p in GROUPS[g]]
    print(f"restoring {'ALL' if patterns is None else args.only} from {REPO} into {ROOT} ...", flush=True)
    snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=ROOT,
                      allow_patterns=patterns, token=TOKEN)
    print("done — artifacts restored to their repo paths.")

if __name__ == "__main__":
    main()
