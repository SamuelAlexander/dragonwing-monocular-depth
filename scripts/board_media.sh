#!/usr/bin/env bash
# Record the NPU output every picture and video in the guide is drawn from.
#
# Runs on the board, from the project root. Each clip goes through each model
# once and lands in results/nearness/<clip>/<model>.npz; render_media.py then
# composes the hero, the failure figure and the demo-modes clip from those files
# on any computer, without changing a pixel the NPU produced.
#
#   ./scripts/board_media.sh
set -euo pipefail
PY=./venv/bin/python
QUIET="Completed stage|Starting stage|spill_|fill_|write_total|read_total|=====|rpcmem|^ *\[|^INFO|^WARNING"

M=models
MODELS=("$M/dav2s_518x392_float.tflite" "$M/dav2s_518x392_w8a8.tflite" "$M/da3_518x518_float.tflite"
        "$M/yolo26m-depth_576x768_w8a8.tflite" "$M/yolo26n-depth_576x768_w8a8.tflite")

for clip in market-crowd night-market road-traffic-lights; do
    $PY scripts/dump_nearness.py --source "test-data/$clip.mp4" --frames 150 \
        --models "${MODELS[@]}" 2>&1 | grep -vE "$QUIET"
done
# the office clip, whole, for the demo-modes clip
$PY scripts/dump_nearness.py --source test-data/room-desk.mp4 --frames 0 \
    --models "${MODELS[@]}" 2>&1 | grep -vE "$QUIET"
