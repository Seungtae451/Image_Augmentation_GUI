#!/usr/bin/env bash
# Start the Image Augmentation GUI on http://127.0.0.1:7862/ (extra args pass through, e.g. --dataset /data/x --port 7863).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "Run setup first:  bash scripts/setup.sh"; exit 1; }
# ROS / conda PYTHONPATH would leak foreign packages into the environment.
[ "${AUG_KEEP_PYTHONPATH:-0}" = "1" ] || unset PYTHONPATH PYTHONHOME
exec .venv/bin/python image_aug_gui/image_aug_gui.py "$@"
