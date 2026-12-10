#!/usr/bin/env bash
# One command on the Pi: check the setup, package the model once, then run the segmentation runner.
#   raspberry_pi/run_imx500_seg.sh --check            # setup checks only, camera not started
#   raspberry_pi/run_imx500_seg.sh [runner options]   # e.g. --seconds 60 --hoop --video ~/run.mp4
# Logs go to ~/imx500-seg-logs/ unless --log is given. See testudo_training/IMX500.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# hoop_seg_v2: the underwater_seg_trial model fine-tuned on the 2026-12-08 hoop frames (HOOP_RETRAIN.md).
# IMX500_SEG_MODEL_DIR=$PWD/testudo_training/runs/underwater_seg_trial_imx/best_imx_model goes back to the old one.
MODEL_DIR="${IMX500_SEG_MODEL_DIR:-$ROOT/testudo_training/runs/hoop_seg_v2_imx/best_imx_model}"
RPK="$MODEL_DIR/rpk/network.rpk"
PYTHON="${PYTHON:-/usr/bin/python3}"  # system Python: picamera2 comes from apt
problems=0

say() { printf '%s\n' "$*"; }
fail() { say "PROBLEM: $*"; problems=$((problems + 1)); }

check_only=0
args=()
for arg in "$@"; do
  if [[ "$arg" == "--check" ]]; then check_only=1; else args+=("$arg"); fi
done

[[ -f "$MODEL_DIR/packerOut.zip" ]] || fail "missing $MODEL_DIR/packerOut.zip (pull the branch)"
[[ -f "$MODEL_DIR/labels.txt" ]] || fail "missing $MODEL_DIR/labels.txt"
command -v imx500-package >/dev/null || fail "imx500-package not found: sudo apt install imx500-all"
"$PYTHON" - <<'EOF' || fail "Python packages missing: sudo apt install python3-picamera2 python3-opencv"
import cv2, numpy
from picamera2 import Picamera2
from picamera2.devices import IMX500
print(f"python ok: numpy {numpy.__version__}, opencv {cv2.__version__}")
EOF
if command -v rpicam-hello >/dev/null; then
  # Capture first: grep -q exiting early would SIGPIPE rpicam-hello and fail the pipe under pipefail.
  cameras="$(rpicam-hello --list-cameras 2>&1 || true)"
  if ! grep -qi imx500 <<<"$cameras"; then
    fail "no IMX500 camera listed by rpicam-hello --list-cameras (is another program using it?)"
    say "$cameras"
  fi
else
  fail "rpicam-hello not found: sudo apt install rpicam-apps"
fi

if (( problems == 0 )) && [[ ! -f "$RPK" || "$MODEL_DIR/packerOut.zip" -nt "$RPK" ]]; then
  say "Packaging $MODEL_DIR/packerOut.zip -> $RPK (once per model)"
  imx500-package -i "$MODEL_DIR/packerOut.zip" -o "$MODEL_DIR/rpk" || fail "imx500-package failed"
  [[ -f "$RPK" ]] || fail "imx500-package did not produce $RPK"
fi

if (( problems > 0 )); then
  say "$problems problem(s); fix them and run again."
  exit 1
fi
say "Setup ok: $RPK"
if (( check_only )); then exit 0; fi

has_log=0
for arg in "$@"; do
  if [[ "$arg" == "--log" || "$arg" == --log=* ]]; then has_log=1; fi  # an if, not &&: set -e
done
if [[ "$has_log" == 0 ]]; then
  mkdir -p "$HOME/imx500-seg-logs"
  args+=(--log "$HOME/imx500-seg-logs/seg-$(date +%Y%m%dT%H%M%S).jsonl")
fi
cd "$ROOT"
say "Starting the runner (Ctrl+C stops it)."
exec "$PYTHON" raspberry_pi/imx500_seg.py --model "$RPK" --labels "$MODEL_DIR/labels.txt" ${args[@]+"${args[@]}"}
