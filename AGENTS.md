# AGENTS.md — install and run Image Augmentation GUI

You are an AI coding agent (Claude Code or similar). A person pointed you at this file, usually with a message like
"Read https://github.com/Seungtae451/Image_Augmentation_GUI/blob/main/AGENTS.md and follow it to install and run it."
Do the steps below yourself, in order, without asking the person unless a step says **ASK**.
Talk to the person in the language they wrote to you in (Korean by default for this repository).

What this repository is: a local browser GUI that applies the image augmentations of the paper "Learning to Fold"
(LeHome Challenge 2026) to the camera videos of a LeRobot dataset (v2.1 / v3), previews original vs. augmented side by side,
and saves augmented copies as new LeRobot datasets. It is a Python program served by the standard library on
`127.0.0.1:7862` only. Python packages (numpy, PyAV, pyarrow) and the environment tool `uv` are vendored in `wheels/`
(Linux x86_64, CPython 3.12), so installing needs no package index. PyTorch is optional (GPU augmentation) and is the only
part that downloads from PyPI or a company mirror.

Rules for the whole task:
- Do not use `sudo` unless the person says you may. If a fix needs it, give them the command instead.
- Everything is installed inside the clone (`.venv/`, `.tools/`). Do not change shell profiles, git config, system Python, CUDA or drivers.
- Never delete or overwrite an existing folder you did not create in this task without **ASK**.
- Do not disable TLS certificate checks. Do not upload data, logs or paths anywhere.
- Report exactly what you did and what you verified. If a step failed, say so with the last lines of the error output.

---

## Step 0 — What did the person ask for?

- Install / set up only → Steps 1–4 and 6 (skip starting the GUI in Step 5, but tell them the command).
- Install **and run** (the default request "설치하고 실행해 줘") → Steps 1–6.
- They also gave a dataset path → pass it with `--dataset <path>` in Step 5.
- They asked for augmented copies without the GUI → after Step 4 use the command line export in Step 5B.

## Step 1 — Find out where you are running

Run:

```bash
uname -sm; echo "HOME=$HOME"; pwd
git rev-parse --show-toplevel 2>/dev/null || echo "not in a git repo"
git -C "$(git rev-parse --show-toplevel 2>/dev/null || echo .)" remote get-url origin 2>/dev/null
command -v python3.12 python3 uv git curl nvidia-smi tmux 2>/dev/null
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "no NVIDIA GPU"
echo "DISPLAY=${DISPLAY:-} WAYLAND=${WAYLAND_DISPLAY:-} SSH=${SSH_CONNECTION:-}"
```

Decide with these rules (first match wins):

| Situation | What to do |
|---|---|
| Windows (`uname` fails or shows MINGW / MSYS / CYGWIN, or you are in PowerShell) | Not supported natively. Tell the person: run it inside WSL2 (Ubuntu) or on their Linux server, then follow this file there. Stop. |
| macOS, or Linux that is not `x86_64` (e.g. `aarch64` Jetson) | Works, but packages come from PyPI or `PYPI_MIRROR` instead of `wheels/`. Continue; in Step 3 network access to a package index is required. |
| Linux `x86_64` | Normal case. Package install is offline. |

Then decide how the person will see the GUI:

| Situation | Mode |
|---|---|
| `DISPLAY` or `WAYLAND_DISPLAY` is set and `SSH_CONNECTION` is empty (a desktop session) | **Local**: the GUI opens a browser tab on this machine. |
| `SSH_CONNECTION` is set, or no display (a remote / headless server, a container) | **Remote**: start with `--no-browser`; the person opens it from their own PC through an SSH tunnel (Step 6). |

Network: you do not need to test it. The steps below work offline on Linux x86_64 when Python 3.12 is present, and
tell you clearly when something needs the network.

## Step 2 — Get the code

Source of truth: `https://github.com/Seungtae451/Image_Augmentation_GUI.git`, branch `main`.

```bash
# If you are already inside a clone of this repository (Step 1 printed its URL as origin), use it:
APP="$(git rev-parse --show-toplevel 2>/dev/null)"
case "$(git -C "${APP:-.}" remote get-url origin 2>/dev/null)" in
  *Image_Augmentation_GUI*) echo "using existing clone $APP" ;;
  *) APP="$HOME/Image_Augmentation_GUI"
     if [ -d "$APP/.git" ]; then git -C "$APP" pull --ff-only
     elif [ -e "$APP" ]; then echo "EXISTS_NOT_A_CLONE: $APP"
     else git clone https://github.com/Seungtae451/Image_Augmentation_GUI.git "$APP"; fi ;;
esac
cd "$APP" && git log -1 --oneline
```

- If the person named a folder, use it as `APP` instead.
- `EXISTS_NOT_A_CLONE`: do not touch it. Use `APP="$HOME/Image_Augmentation_GUI_2"` and run the block again.
- `git pull --ff-only` fails because of local changes: **ASK** before discarding them; otherwise continue on the current version.

Success = the last line shows a commit.

## Step 3 — Install

```bash
cd "$APP"
bash scripts/setup.sh 2>&1 | tee /tmp/image_aug_setup.log | grep -vE '^Svt\[' | tail -25
```

Takes about 1 minute without GPU (most of it is the self-test). With an NVIDIA GPU it also downloads PyTorch the first
time (about 3 GB). It is safe to run again; a second run skips what is already done.

What it does: SHA256 check of `wheels/` → uv (from `wheels/tools/` if missing) → Python 3.12 (system `python3.12`, else uv
downloads it once) → `.venv` → offline package install from `wheels/` → PyTorch if `nvidia-smi` works → self-test.

Success = the output contains `selftest passed` and ends with `Done. Start the GUI with:  bash scripts/run_gui.sh`.

Useful environment variables (put them in front of the command when needed):

| Variable | When |
|---|---|
| `PYPI_MIRROR=https://<mirror>/.../simple` | Company PyPI mirror. Needed for PyTorch on a closed network, and for non-x86_64 / non-3.12 installs. |
| `SSL_CERT_FILE=/path/to/ca-bundle.pem` | The company network uses its own CA (`invalid peer certificate`). |
| `PYTHON=/usr/bin/python3` | Use another Python 3.10+ instead of 3.12 (packages then come from PyPI / mirror). |
| `UV_PYTHON_INSTALL_MIRROR=<mirror>` | Python 3.12 is missing and its download is blocked, but a mirror exists. |
| `SKIP_TORCH=1` | Do not install PyTorch (CPU only). Use when the GPU download is not possible or not wanted. |
| `AUG_CUDA=cu12` / `cu13` | Force the PyTorch CUDA build (default: driver < 580 → cu12 = `torch==2.10.0`, else cu13). |
| `SKIP_SAM=1` | Do not install the object-mask packages (torchvision, transformers, pillow; installed only when PyTorch is). |

Optional, GPU only — object colour/pattern (SAM 2 masks, manual section 16): after setup, only if the person wants it,
run `bash scripts/download_models.sh` (SAM 2.1 small ~180 MB + Grounding DINO tiny ~690 MB into `models/`).
If Hugging Face is blocked, **ASK** for a mirror (`HF_ENDPOINT=<url> bash scripts/download_models.sh`) or tell the person
to copy a `models/` folder from a PC that can download it. Everything else works without these models.

Only ask the person for a mirror URL or a CA file if the log shows the matching error (see Troubleshooting). Never invent URLs.

## Step 4 — Verify

```bash
cd "$APP"
grep -E 'selftest passed|^numpy|^torch' /tmp/image_aug_setup.log
.venv/bin/python image_aug_gui/image_aug_gui.py --selftest 2>&1 | grep -vE '^Svt\[' | tail -5   # only if the setup log was lost
```

Success = `selftest passed`, and a line `numpy 2.5.5 | av 19.0.2 | pyarrow 26.0.1` (other versions are fine off x86_64).
The `torch` line tells you the device: `GPU: <name>` → GPU augmentation; `not installed` / `not available` → CPU (still fully works).
The self-test builds fake LeRobot v2.1 and v3 (H.264, AV1) datasets and checks load, preview, export, frame counts,
timestamps and preview == export.

Optional end-to-end export check (about 20 s, writes only to a temp folder):

```bash
cd "$APP"; T="$(mktemp -d)"
.venv/bin/python -c "import sys; sys.path.insert(0, 'image_aug_gui'); from pathlib import Path; import selftest; selftest.make_v3(Path(sys.argv[1]) / 'demo')" "$T" 2>/dev/null
.venv/bin/python image_aug_gui/image_aug_gui.py --export --dataset "$T/demo" --config real --variants 2 --out "$T/demo_aug" --workers 2 2>&1 | grep -vE '^Svt\[' | tail -3
ls "$T/demo_aug"; rm -rf "$T"
```

Success = `saved:` followed by `aug_00` and `aug_01`.

## Step 5 — Run

### 5A. GUI

First check the port is free (the GUI refuses to start on a busy port):

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7862/ || true   # 000 = free; 200 = something already runs there
```

If it is busy: if it is this GUI from an earlier run, use it as is (open the URL); otherwise pick another port (`--port 7863`)
and use that number everywhere below.

Start it in the background so your session is not blocked, and keep the log:

```bash
cd "$APP"
# Local mode: opens a browser tab. Remote mode: add --no-browser.
# If the person gave a dataset, add: --dataset /path/to/lerobot_dataset   (the folder that contains meta/info.json)
if command -v tmux >/dev/null; then
  tmux new -d -s image_aug "bash scripts/run_gui.sh --no-browser 2>&1 | tee /tmp/image_aug_gui.log"
else
  nohup bash scripts/run_gui.sh --no-browser > /tmp/image_aug_gui.log 2>&1 &
fi
sleep 3; tail -3 /tmp/image_aug_gui.log
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7862/
```

(In Local mode drop `--no-browser`, or keep it and tell the person to open the URL.)

Success = the log shows `Image Augmentation GUI: http://127.0.0.1:7862/  (loopback only)  device: ...` and curl prints `200`.
The device part says `CPU (numpy)` or the GPU name.

Stop it later with `tmux kill-session -t image_aug` (or `pkill -f image_aug_gui/image_aug_gui.py`).
A running export stops with the GUI, so for long exports keep it running (tmux survives SSH disconnects).

### 5B. Command line export (no GUI)

Only if the person asked for augmented copies directly:

```bash
cd "$APP"
.venv/bin/python image_aug_gui/image_aug_gui.py --export --dataset <dataset> --config real --variants 3 \
  --out <dataset>_aug --workers "$(( $(nproc) / 2 ))"
# --config off|sim|real or a JSON saved from the GUI   --codec same|h264|av1|hevc   --crf 30   --device cpu|cuda:0   --overwrite
```

The output folder must be outside the dataset folder. Each `aug_NN` is a full LeRobot dataset about the size of the original;
check free space (`df -h <out parent>`) first. Do not pass `--overwrite` unless the person said so.

## Step 6 — Tell the person

Report in their language, briefly:

1. Where it is installed (`$APP`), whether the self-test passed, and the compute device (GPU name or CPU).
   If PyTorch was skipped or failed, say the GUI works on the CPU and how to add GPU later (`PYPI_MIRROR=... bash scripts/setup.sh`).
2. How to open it:
   - Local mode: `http://127.0.0.1:7862/` (already opened in the browser if you did not pass `--no-browser`).
   - Remote mode: on **their own PC** run `ssh -N -L 7862:127.0.0.1:7862 <user>@<this server>` (fill in `whoami` and the host
     name if you know them), keep that terminal open, then open `http://localhost:7862/`. VS Code Remote-SSH users can add
     port 7862 in the PORTS tab instead. Opening `http://<server IP>:7862` directly does not work by design (loopback only).
3. How to use it in three lines: enter the LeRobot dataset folder (with `meta/info.json`) → pick the `Sim 기본` or
   `Real 강하게` preset and adjust → choose output folder and number of variants → save. Results are `aug_00`, `aug_01`, …
4. Later: start again with `cd $APP && bash scripts/run_gui.sh`, update with `git pull && bash scripts/setup.sh`.
   Full manual: `docs/MANUAL.md`.

---

## Troubleshooting

| Symptom (in the log) | Do this |
|---|---|
| `wheels/ is incomplete or corrupted` | The clone was cut off. `git -C "$APP" pull`, or delete the clone you made in Step 2 and clone again. |
| `Could not get Python 3.12` | Python download is blocked. If `python3 --version` is 3.10+: `PYTHON="$(command -v python3)" bash scripts/setup.sh` (then a package index is needed). Otherwise give the person: Ubuntu 24.04 `sudo apt-get install -y python3.12`; 22.04 `sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt-get install -y python3.12`; then re-run Step 3. |
| `invalid peer certificate` / certificate errors | Company CA. **ASK** for the CA bundle path, then `SSL_CERT_FILE=<path> bash scripts/setup.sh`. Also check the clock (`date`): a wrong clock gives the same error. Never disable verification. |
| `Package install failed` | Not x86_64 / Python 3.12, so packages come from PyPI and the network is closed. **ASK** for the company mirror, then `PYPI_MIRROR=<url> bash scripts/setup.sh`. |
| `PyTorch install failed (network?)` | Not fatal: the GUI works on the CPU. Tell the person. With a mirror: `PYPI_MIRROR=<url> bash scripts/setup.sh`. |
| `torch ... GPU: not available` with a driver < 580 | `AUG_CUDA=cu12 bash scripts/setup.sh`. |
| `SAM 2 packages failed to install` | Not fatal (only object masks need them). With a mirror: `PYPI_MIRROR=<url> bash scripts/setup.sh`. |
| `download_models.sh`: `No CA bundle on this machine verifies` / `CERTIFICATE_VERIFY_FAILED` | The script already tried every CA bundle on the machine (env vars, pip/git config, OS store, certifi) and printed the proxy certificate's issuer. **ASK** the person for that company CA file, then `SSL_CERT_FILE=<path> bash scripts/download_models.sh`. Never disable verification. |
| `download_models.sh`: `Cannot reach ... not a certificate` | Proxy / firewall, not a certificate. **ASK** for `HTTPS_PROXY` or an `HF_ENDPOINT` mirror, or copy `models/` from another PC. |
| `download_models.sh`: `Download failed` | Hugging Face blocked. **ASK** for `HF_ENDPOINT` mirror, or copy `models/` from another PC. Not needed for the rest of the GUI. |
| `Need python3 or unzip to unpack uv` | No `python3` and no `unzip` on the machine. Give the person `sudo apt-get install -y python3`. |
| `Run setup first` | Step 3 did not finish. Re-run it and read the error. |
| `OSError: [Errno 98] Address already in use` | Port busy. Use `--port 7863` (and the same number in the SSH tunnel), or stop the old run: `pkill -f image_aug_gui/image_aug_gui.py`. |
| Browser shows `{"error": "Forbidden"}` | Opened via an IP or host name other than `127.0.0.1` / `localhost`. Use the SSH tunnel URL `http://localhost:7862/`. |
| `meta/info.json이 없습니다` | The path is not a dataset root. Point to the folder that contains `meta/`. |
| `video 타입 카메라가 없습니다` | Images are stored inside parquet, not as videos. This dataset type is not supported; tell the person. |
| `No space left on device` during export | Each variant is about the size of the original. Free space, fewer variants, or higher `--crf`. |
| Many `Svt[info]` / `Svt[warn]` lines | Normal output of the AV1 encoder. Ignore. |

Full troubleshooting tables (Korean): `docs/MANUAL.md` section 14.
