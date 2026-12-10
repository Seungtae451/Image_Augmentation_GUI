#!/usr/bin/env bash
# Downloads the object-mask models into models/ (once). Run after scripts/setup.sh on a GPU PC.
#
#   bash scripts/download_models.sh            # SAM 2.1 small (~180 MB) + Grounding DINO tiny (~690 MB)
#   SAM=large bash scripts/download_models.sh  # tiny / small / base-plus / large
#
# Company network (TLS-inspecting proxy, e.g. "CERTIFICATE_VERIFY_FAILED"):
#   The company CA is normally in the OS trust store (that is why uv in setup.sh works: UV_SYSTEM_CERTS=true), but
#   huggingface_hub in .venv (httpx) only trusts certifi's bundle, and its Xet download path (hf_xet, Rust) uses its own
#   TLS and the cas-bridge.xethub.hf.co host. So this script
#     1. finds a CA bundle that verifies HF_ENDPOINT through the proxy (scripts/find_ca_bundle.py): SSL_CERT_FILE,
#        REQUESTS_CA_BUNDLE, CURL_CA_BUNDLE, PIP_CERT / pip config cert, git http.sslCAInfo, the OS bundle (/etc/ssl/certs/...), the system
#        python3's certifi, then .venv's certifi; and exports it as SSL_CERT_FILE / REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE;
#     2. downloads over plain HTTPS like the old `huggingface-cli` 0.x did (HF_HUB_DISABLE_XET=1; set it to 0 to use Xet);
#     3. if .venv still fails, retries with a `huggingface-cli` / `hf` outside .venv (same CA, same settings).
#   Explicit CA file:     SSL_CERT_FILE=/path/to/ca-bundle.pem bash scripts/download_models.sh
#   Hugging Face mirror:  HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh
#   No access at all: run this on a PC that has access, then copy the whole models/ folder into this repository
#   (models/sam2.1-hiera-small/, models/grounding-dino-tiny/). The GUI only reads local folders, never the network.
# Manual equivalent (repository root):
#   huggingface-cli download facebook/sam2.1-hiera-small --local-dir models/sam2.1-hiera-small
#   huggingface-cli download IDEA-Research/grounding-dino-tiny --local-dir models/grounding-dino-tiny
# Licenses: SAM 2.1 (facebook/sam2.1-hiera-*) Apache-2.0, Grounding DINO (IDEA-Research/grounding-dino-*) Apache-2.0.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
[ -x .venv/bin/python ] || { echo "Run bash scripts/setup.sh first."; exit 1; }
unset PYTHONPATH PYTHONHOME
SAM="${SAM:-small}"
DET="${DETECTOR:-tiny}"
JOBS=("facebook/sam2.1-hiera-$SAM models/sam2.1-hiera-$SAM")
[ "$DET" != "none" ] && JOBS+=("IDEA-Research/grounding-dino-$DET models/grounding-dino-$DET")
PATTERNS=("*.json" "*.safetensors" "*.txt" "*.model")
have() { [ -f "$1/config.json" ] && ls "$1"/*.safetensors >/dev/null 2>&1; }
need=0; for job in "${JOBS[@]}"; do read -r _ dst <<<"$job"; have "$dst" || need=1; done
[ $need = 0 ] && { echo "All models are already in models/. Start the GUI: bash scripts/run_gui.sh"; exit 0; }
echo "Hugging Face: ${HF_ENDPOINT:-https://huggingface.co}"
# The old huggingface-cli (0.x) downloaded over plain HTTPS; Xet needs another host and its own TLS stack.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
[ -n "${HTTPS_PROXY:-${https_proxy:-}}" ] && echo "Proxy: ${HTTPS_PROXY:-${https_proxy:-}}" | sed -E 's#//[^@/]*@#//***@#'

[ -n "${SSL_CERT_FILE:-}" ] && [ ! -f "$SSL_CERT_FILE" ] && { echo "SSL_CERT_FILE=$SSL_CERT_FILE does not exist"; exit 1; }
# A python3 outside .venv (the one the old huggingface-cli ran with).
SYS_PY="$(PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v "^$ROOT/.venv" | paste -sd:)" command -v python3 2>/dev/null || true)"
CANDS=("${SSL_CERT_FILE:-}" "${REQUESTS_CA_BUNDLE:-}" "${CURL_CA_BUNDLE:-}" "${PIP_CERT:-}")
[ -n "$SYS_PY" ] && CANDS+=("$("$SYS_PY" -m pip config get global.cert 2>/dev/null || true)")
CANDS+=("$(git config --get http.sslCAInfo 2>/dev/null || true)")
CANDS+=(/etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
        /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem)
[ -n "$SYS_PY" ] && CANDS+=("$("$SYS_PY" -c 'import certifi; print(certifi.where())' 2>/dev/null || true)")
CANDS+=("$(.venv/bin/python -c 'import certifi; print(certifi.where())' 2>/dev/null || true)")
PROBE="${HF_ENDPOINT:-https://huggingface.co}"; PROBE="${PROBE%/}/api/models/facebook/sam2.1-hiera-${SAM:-small}"
echo "Checking HTTPS certificate for ${PROBE%%/api/*}"
CA="$(.venv/bin/python -I scripts/find_ca_bundle.py "$PROBE" "${CANDS[@]}")"; rc=$?
case $rc in
  0) export SSL_CERT_FILE="$CA" REQUESTS_CA_BUNDLE="$CA" CURL_CA_BUNDLE="$CA"; echo "CA bundle: $CA" ;;
  2) cat <<MSG

Cannot reach ${PROBE%%/api/*} (see the line above): this is the network/proxy, not a certificate.
 - proxy: export HTTPS_PROXY=http://<proxy>:<port>  (the same one pip / git use), then run again
 - mirror: HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh
 - or copy models/ from a PC that can download it.
MSG
     exit 1 ;;
  *) cat <<MSG

No CA bundle on this machine verifies ${PROBE%%/api/*} (the company proxy's CA is missing; issuer printed above).
 - Find the company CA file (IT guide, or where pip / git / the old huggingface-cli get it):
     echo \$REQUESTS_CA_BUNDLE \$SSL_CERT_FILE; python3 -m pip config list; git config --get http.sslCAInfo
   then:  SSL_CERT_FILE=/path/to/company-ca.pem bash scripts/download_models.sh
 - Or install it system-wide once (then setup.sh, pip and this script all use it):
     sudo cp company-ca.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates
 - A wrong clock gives the same error: check  date
MSG
     exit 1 ;;
esac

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
 - certificate error even with the CA above: send the last lines of this output.
   Workaround with your old CLI (same folders):  huggingface-cli download facebook/sam2.1-hiera-$SAM --local-dir models/sam2.1-hiera-$SAM
 - mirror:  HF_ENDPOINT=https://<mirror> bash scripts/download_models.sh
 - or copy models/ from a PC that can download it.
MSG
  exit 1
fi
echo "Done. Start the GUI: bash scripts/run_gui.sh  (models are read from models/)"
