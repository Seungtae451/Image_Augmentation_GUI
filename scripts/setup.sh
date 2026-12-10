#!/usr/bin/env bash
# One-time setup (Linux). Safe to re-run. Creates .venv (Python 3.12) with numpy, PyAV, pyarrow (+ PyTorch, and the
# SAM 2 packages for object masks, if an NVIDIA GPU is present).
#
#   git clone https://github.com/Seungtae451/Image_Augmentation_GUI.git && cd Image_Augmentation_GUI
#   bash scripts/setup.sh
#
# Blocked networks: everything Python needs is in this repository (wheels/), so on Linux x86_64 the packages are
# installed with no network at all. uv (the environment tool) is in wheels/tools/ too. Only Python 3.12 itself must
# exist: the system python3.12 is used if present, otherwise uv downloads it once.
#   - Python download blocked:  sudo apt-get install -y python3.12   (Ubuntu 24.04 has it; 22.04: deadsnakes PPA)
#                               or UV_PYTHON_INSTALL_MIRROR=<mirror of python-build-standalone releases>
#                               or PYTHON=/path/to/python3.10+  (then packages come from PyPI / PYPI_MIRROR)
#   - Company PyPI mirror (only needed off x86_64 or with another Python):  PYPI_MIRROR=https://<mirror>/.../simple
#   - Internal CA for the mirror / proxy:  SSL_CERT_FILE=/path/to/company-ca-bundle.pem
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }

export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}"
MIRROR="${PYPI_MIRROR:-}"
[ -n "$MIRROR" ] && { export UV_DEFAULT_INDEX="$MIRROR" PIP_INDEX_URL="$MIRROR"; echo "Using PyPI mirror: $MIRROR"; }
[ -n "${SSL_CERT_FILE:-}" ] && { [ -f "$SSL_CERT_FILE" ] || die "SSL_CERT_FILE=$SSL_CERT_FILE does not exist"; \
  export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE" CURL_CA_BUNDLE="$SSL_CERT_FILE"; }
# A PYTHONPATH from ROS / conda leaks foreign packages into the venv. Ignore it here (run_gui.sh does the same).
if [ -n "${PYTHONPATH:-}" ] || [ -n "${PYTHONHOME:-}" ]; then
  echo "Ignoring PYTHONPATH=${PYTHONPATH:-} PYTHONHOME=${PYTHONHOME:-}"; unset PYTHONPATH PYTHONHOME
fi
ARCH="$(uname -m)"

say "Vendored wheels (wheels/)"
(cd wheels && sha256sum -c --quiet SHA256SUMS) || die "wheels/ is incomplete or corrupted. Run: git pull  (git-lfs is not used)"
echo "ok  $(ls wheels/*.whl | wc -l) wheels, SHA256 checked"

say "uv (Python environment manager)"
export PATH="$ROOT/.tools/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  if [ "$ARCH" = "x86_64" ]; then
    echo "Installing uv from wheels/tools/ (no network) into .tools/bin"
    mkdir -p .tools/bin
    PYX="$(command -v python3 || true)"
    if [ -n "$PYX" ]; then
      "$PYX" - "$ROOT" <<'PY'
import sys, zipfile, glob, os
root = sys.argv[1]
whl = glob.glob(os.path.join(root, "wheels/tools/uv-*.whl"))[0]
with zipfile.ZipFile(whl) as z:
    for name in z.namelist():
        if name.endswith("/scripts/uv"):
            dst = os.path.join(root, ".tools/bin/uv")
            with open(dst, "wb") as f:
                f.write(z.read(name))
            os.chmod(dst, 0o755)
PY
    elif command -v unzip >/dev/null; then
      unzip -o -j -q wheels/tools/uv-*.whl '*/scripts/uv' -d .tools/bin && chmod +x .tools/bin/uv
    else
      die "Need python3 or unzip to unpack uv. Install one:  sudo apt-get install -y python3"
    fi
  else
    curl -LsSf --max-time 60 https://astral.sh/uv/install.sh | sh || python3 -m pip install --user uv \
      || die "Could not install uv. Install it manually: https://docs.astral.sh/uv/"
  fi
fi
uv --version
uv help 2>/dev/null | grep -q -- --system-certs || export UV_NATIVE_TLS=1  # name in uv < 0.9

say "Python"
PY="${PYTHON:-3.12}"
if [ -z "${PYTHON:-}" ] && ! uv python find 3.12 >/dev/null 2>&1; then
  echo "No Python 3.12 found; uv downloads one (about 30 MB)."
  uv python install 3.12 || die "Could not get Python 3.12.
 - Ubuntu 24.04:  sudo apt-get install -y python3.12
 - Ubuntu 22.04:  sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt-get install -y python3.12
 - or a mirror:   UV_PYTHON_INSTALL_MIRROR=<mirror> bash scripts/setup.sh
 - or any Python 3.10+:  PYTHON=/usr/bin/python3 bash scripts/setup.sh   (packages then come from PyPI or PYPI_MIRROR)"
fi
uv venv --allow-existing -p "$PY" .venv
VER="$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "venv: .venv (Python $VER)"

say "Packages"
export VIRTUAL_ENV="$ROOT/.venv"
if [ "$ARCH" = "x86_64" ] && [ "$VER" = "3.12" ] \
   && uv pip install --offline --no-index --find-links wheels -r requirements.txt; then
  echo "Installed from wheels/ (offline)."
else
  echo "Vendored wheels do not fit ($ARCH, Python $VER); installing from ${MIRROR:-PyPI}."
  IDX=(); [ -n "$MIRROR" ] && IDX=(--index-url "$MIRROR")
  if [ "$VER" = "3.12" ]; then
    uv pip install "${IDX[@]}" --find-links wheels -r requirements.txt
  else
    uv pip install "${IDX[@]}" "numpy>=1.24" "av>=12" "pyarrow>=14"
  fi || die "Package install failed. Behind a company network:  PYPI_MIRROR=https://<mirror>/.../simple bash scripts/setup.sh
 Internal CA:  SSL_CERT_FILE=/path/to/ca-bundle.pem bash scripts/setup.sh"
fi

say "PyTorch (optional: GPU augmentation)"
# Augmentation runs on the GPU when PyTorch sees one (5-10x faster saving), else on the CPU with numpy as before.
# PyTorch is ~3 GB with its CUDA libraries, so it is not in wheels/: it comes from PyPI or PYPI_MIRROR, into .venv only.
# The system CUDA and the driver are never touched. SKIP_TORCH=1 skips it; AUG_CUDA=cu12 / cu13 forces a build.
if [ "${SKIP_TORCH:-0}" = "1" ]; then
  echo "SKIP_TORCH=1: CPU only."
elif ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo "No NVIDIA GPU / driver found: CPU only (install the driver, then re-run this script to add GPU support)."
else
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
  flavor="${AUG_CUDA:-}"
  [ -z "$flavor" ] && { [ "${drv:-0}" -lt 580 ] && flavor=cu12 || flavor=cu13; }
  # cu12: torch 2.10.0, the last PyPI build for CUDA 12 (12.8, driver >= 525). cu13: newest PyPI torch (driver >= 580).
  if [ "$flavor" = "cu12" ]; then TORCH="torch==2.10.0"; else TORCH="torch"; fi
  echo "Driver $drv -> $flavor ($TORCH)"
  IDX=(); [ -n "$MIRROR" ] && IDX=(--index-url "$MIRROR")
  if .venv/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
     && [ "$(cat .venv/.torch_flavor 2>/dev/null)" = "$flavor" ]; then
    echo "PyTorch already installed."
  elif echo "Installing PyTorch (about 3 GB download the first time)" && uv pip install "${IDX[@]}" "$TORCH"; then
    echo "$flavor" > .venv/.torch_flavor
  else
    printf '\n\033[1;33m%s\033[0m\n' "PyTorch install failed (network?). The GUI still works on the CPU.
 Retry later with:  bash scripts/setup.sh    (company mirror: PYPI_MIRROR=..., skip: SKIP_TORCH=1)"
  fi
fi

say "SAM 2 packages (optional: object masks for object colour / pattern)"
# torchvision + transformers + pillow, matched to the installed torch (never upgrades it). SKIP_SAM=1 skips this.
# The models themselves are separate:  bash scripts/download_models.sh   (or copy models/ from another PC).
if [ "${SKIP_SAM:-0}" = "1" ]; then
  echo "SKIP_SAM=1: no object masks."
elif ! TV="$(.venv/bin/python -c 'import torch; print(torch.__version__.split("+")[0])' 2>/dev/null)"; then
  echo "No PyTorch: object masks need a GPU PC (the rest of the GUI works)."
elif .venv/bin/python -c "import torchvision, transformers, PIL; from transformers import Sam2VideoModel" 2>/dev/null; then
  echo "Already installed."
else
  IDX=(); [ -n "$MIRROR" ] && IDX=(--index-url "$MIRROR")
  uv pip install "${IDX[@]}" "torch==$TV" torchvision "transformers>=4.57,<6" pillow \
    || printf '\n\033[1;33m%s\033[0m\n' "SAM 2 packages failed to install (network?). Everything else works; retry: bash scripts/setup.sh"
fi
if [ -d models ] && ls models/sam2* >/dev/null 2>&1; then echo "models/: $(ls models | tr '\n' ' ')";
else echo "No models/ yet. For object masks run:  bash scripts/download_models.sh"; fi

say "Checks"
.venv/bin/python -c "import numpy, av, pyarrow; print('numpy', numpy.__version__, '| av', av.__version__, '| pyarrow', pyarrow.__version__)"
.venv/bin/python - <<'PY'
try:
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print("torch", torch.__version__, "| GPU:", gpu or "not available -> augmentation on CPU")
except Exception as exc:
    print("torch not installed -> augmentation on CPU", f"({type(exc).__name__})" if not isinstance(exc, ImportError) else "")
PY
.venv/bin/python image_aug_gui/image_aug_gui.py --selftest

say "Done. Start the GUI with:  bash scripts/run_gui.sh"
