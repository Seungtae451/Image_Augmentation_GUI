#!/usr/bin/env bash
# One-time setup (Linux). Safe to re-run. Creates .venv (Python 3.12) with numpy, PyAV and pyarrow.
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

say "Checks"
.venv/bin/python -c "import numpy, av, pyarrow; print('numpy', numpy.__version__, '| av', av.__version__, '| pyarrow', pyarrow.__version__)"
.venv/bin/python image_aug_gui/image_aug_gui.py --selftest

say "Done. Start the GUI with:  bash scripts/run_gui.sh"
