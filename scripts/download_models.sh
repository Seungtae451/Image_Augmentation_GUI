#!/usr/bin/env bash
# Downloads the object-mask models into models/ (once). Run after scripts/setup.sh on a GPU PC.
#
#   bash scripts/download_models.sh            # SAM 2.1 small (~180 MB) + Grounding DINO tiny (~690 MB)
#   SAM=large bash scripts/download_models.sh  # tiny / small / base-plus / large
#
# Blocked networks / company certificates:
#   - Company CA:  SSL_CERT_FILE=/path/to/ca-bundle.pem bash scripts/download_models.sh
#     (REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE are used too). The huggingface_hub in .venv (1.x, httpx) does NOT read
#     REQUESTS_CA_BUNDLE or a certifi bundle the way older huggingface-cli (requests) did, so a network where the old
#     `huggingface-cli download` worked can fail here with "SSL: CERTIFICATE_VERIFY_FAILED". Then this script retries
#     with the system `huggingface-cli` / `hf` (outside .venv) if there is one.
#   - Hugging Face mirror:   HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh
#   - No access at all: run this on a PC that has access, then copy the whole models/ folder into this repository
#     (models/sam2.1-hiera-small/, models/grounding-dino-tiny/). The GUI only reads local folders, never the network.
# Manual equivalent (repository root):
#   huggingface-cli download facebook/sam2.1-hiera-small --local-dir models/sam2.1-hiera-small
#   huggingface-cli download IDEA-Research/grounding-dino-tiny --local-dir models/grounding-dino-tiny
# Licenses: SAM 2.1 (facebook/sam2.1-hiera-*) Apache-2.0, Grounding DINO (IDEA-Research/grounding-dino-*) Apache-2.0.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
[ -x .venv/bin/python ] || { echo "Run bash scripts/setup.sh first."; exit 1; }
unset PYTHONPATH PYTHONHOME
# One CA setting for every client: httpx reads SSL_CERT_FILE, requests reads REQUESTS_CA_BUNDLE.
if [ -z "${SSL_CERT_FILE:-}" ]; then
  for v in "${REQUESTS_CA_BUNDLE:-}" "${CURL_CA_BUNDLE:-}"; do
    [ -n "$v" ] && [ -f "$v" ] && { export SSL_CERT_FILE="$v"; break; }
  done
fi
if [ -n "${SSL_CERT_FILE:-}" ]; then
  [ -f "$SSL_CERT_FILE" ] || { echo "SSL_CERT_FILE=$SSL_CERT_FILE does not exist"; exit 1; }
  export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE" CURL_CA_BUNDLE="$SSL_CERT_FILE"
  echo "CA bundle: $SSL_CERT_FILE"
fi
SAM="${SAM:-small}"
DET="${DETECTOR:-tiny}"
JOBS=("facebook/sam2.1-hiera-$SAM models/sam2.1-hiera-$SAM")
[ "$DET" != "none" ] && JOBS+=("IDEA-Research/grounding-dino-$DET models/grounding-dino-$DET")
PATTERNS=("*.json" "*.safetensors" "*.txt" "*.model")
echo "Hugging Face: ${HF_ENDPOINT:-https://huggingface.co}"

have() { [ -f "$1/config.json" ] && ls "$1"/*.safetensors >/dev/null 2>&1; }

# A huggingface-cli / hf outside .venv (e.g. pip install --user huggingface_hub) that already works on this network.
system_cli() {
  local c p
  for c in huggingface-cli hf; do
    p="$(PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v "^$ROOT/.venv" | paste -sd:)" command -v "$c" 2>/dev/null)" || continue
    [ -n "$p" ] && { echo "$p"; return 0; }
  done
  return 1
}

failed=()
for job in "${JOBS[@]}"; do
  read -r repo dst <<<"$job"
  if have "$dst"; then echo "ok  $dst (already there)"; continue; fi
  echo "downloading $repo -> $dst"
  if .venv/bin/python - "$repo" "$dst" "${PATTERNS[@]}" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dst, pats = sys.argv[1], sys.argv[2], sys.argv[3:]
try:
    snapshot_download(repo, local_dir=dst, allow_patterns=pats)
except Exception as exc:
    msg = f"{type(exc).__name__}: {exc}"
    cause = exc.__cause__ or exc.__context__
    while cause is not None:  # "local entry not found" hides the real network error
        line = f"{type(cause).__name__}: {cause}"
        if line not in msg:
            msg += "\n    caused by " + line
        cause = cause.__cause__ or cause.__context__
    sys.exit("  failed: " + msg)
PY
  then echo "ok  $dst"; continue; fi
  if cli="$(system_cli)"; then
    echo "  retrying with $cli (the one outside .venv)"
    if "$cli" download "$repo" --local-dir "$dst" --include "${PATTERNS[@]}" && have "$dst"; then echo "ok  $dst"; continue; fi
  fi
  failed+=("$repo")
done

if [ ${#failed[@]} -gt 0 ]; then
  cat <<MSG

Download failed: ${failed[*]}
 - "CERTIFICATE_VERIFY_FAILED": give the company CA bundle:  SSL_CERT_FILE=/path/to/ca.pem bash scripts/download_models.sh
   (If 'huggingface-cli download' works in your normal shell, find its bundle with:
      python3 -c "import certifi; print(certifi.where())"   -> use that path as SSL_CERT_FILE,
    or install huggingface_hub outside .venv (python3 -m pip install --user -U huggingface_hub) and re-run: it is used as a fallback.)
 - mirror:  HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh
 - or copy models/ from a PC that can download it.
MSG
  exit 1
fi
echo "Done. Start the GUI: bash scripts/run_gui.sh  (models are read from models/)"
