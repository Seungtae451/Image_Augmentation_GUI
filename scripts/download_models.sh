#!/usr/bin/env bash
# Downloads the object-mask models into models/ (once). Run after scripts/setup.sh on a GPU PC.
#
#   bash scripts/download_models.sh            # SAM 2.1 small (~180 MB) + Grounding DINO tiny (~690 MB)
#   SAM=large bash scripts/download_models.sh  # tiny / small / base-plus / large
#
# Blocked networks:
#   - Hugging Face mirror:   HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh
#   - No access at all: run this on a PC that has access, then copy the whole models/ folder into this repository
#     (models/sam2.1-hiera-small/, models/grounding-dino-tiny/). The GUI only reads local folders, never the network.
# Licenses: SAM 2.1 (facebook/sam2.1-hiera-*) Apache-2.0, Grounding DINO (IDEA-Research/grounding-dino-*) Apache-2.0.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "Run bash scripts/setup.sh first."; exit 1; }
[ -n "${SSL_CERT_FILE:-}" ] && export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE" CURL_CA_BUNDLE="$SSL_CERT_FILE"
unset PYTHONPATH PYTHONHOME
SAM="${SAM:-small}"
DET="${DETECTOR:-tiny}"
.venv/bin/python - "$SAM" "$DET" <<'PY'
import os, sys
from pathlib import Path
try:
    from huggingface_hub import snapshot_download
except ImportError:
    sys.exit("huggingface_hub is missing: the SAM 2 packages are not installed. Run bash scripts/setup.sh on a GPU PC.")
sam, det = sys.argv[1], sys.argv[2]
jobs = [(f"facebook/sam2.1-hiera-{sam}", f"models/sam2.1-hiera-{sam}")]
if det != "none":
    jobs.append((f"IDEA-Research/grounding-dino-{det}", f"models/grounding-dino-{det}"))
print("Hugging Face:", os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
for repo, dst in jobs:
    if (Path(dst) / "config.json").is_file() and any(Path(dst).glob("*.safetensors")):
        print(f"ok  {dst} (already there)")
        continue
    print(f"downloading {repo} -> {dst}")
    try:
        snapshot_download(repo, local_dir=dst, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    except Exception as exc:
        sys.exit(f"\nDownload failed: {type(exc).__name__}: {exc}\n"
                 " - mirror:  HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh\n"
                 " - or copy models/ from a PC that can download it.")
    print(f"ok  {dst}")
PY
echo "Done. Start the GUI: bash scripts/run_gui.sh  (models are read from models/)"
