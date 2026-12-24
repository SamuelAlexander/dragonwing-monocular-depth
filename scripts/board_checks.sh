#!/usr/bin/env bash
# Re-run, on the board, the checks whose logs the guide links: frame-to-frame
# stability, the range ceiling (deployed models and the YOLO26 builds quantized on
# mixed indoor/outdoor calibration frames), how much each graph spills to DDR, and the
# delegate's option parsing.
#
# Runs on the board, from the project root, with the governor pinned to performance.
#   ./scripts/board_checks.sh
set -uo pipefail
PY=./venv/bin/python
M=models
stamp() { date -Iseconds; }

{
echo "# ./venv/bin/python scripts/temporal.py --model <m> --source test-data/room-empty-static.mp4 --backend htp   ($(stamp), IQ-9075, QAIRT $(cat /etc/qairt-version 2>/dev/null || echo 2.46))"
for m in dav2s_518x392_float dav2s_518x392_w8a8 da3_518x518_float da3_518x518_w8a8 \
         yolo26n-depth_576x768_float yolo26n-depth_576x768_w8a8 \
         yolo26m-depth_576x768_float yolo26m-depth_576x768_w8a8; do
    $PY scripts/temporal.py --model "$M/$m.tflite" --source test-data/room-empty-static.mp4 \
        --backend htp 2>&1 | grep -vE "Completed stage|Starting stage|rpcmem|^ *\[|^INFO|^WARNING|=====|spill_|fill_|_total_bytes"
done
} > results/temporal.log

{
echo "# ./venv/bin/python scripts/range_check.py --models <the models below> --backend htp   ($(stamp), IQ-9075)"
echo "# The delegate's DDR spill/fill summaries print as each model loads, in the order of the table at the end."
$PY scripts/range_check.py --backend htp --models \
    "$M/dav2s_518x392_w8a8.tflite" "$M/da3_518x518_float.tflite" \
    "$M/yolo26n-depth_576x768_w8a8.tflite" "$M/yolo26m-depth_576x768_w8a8.tflite" 2>&1 \
    | grep -vE "Completed stage|Starting stage|rpcmem|^INFO|^WARNING"
} > results/range_check.log

{
echo "# ./venv/bin/python scripts/range_check.py --backend htp --models models/mixedcalib/*.tflite   ($(stamp), IQ-9075)"
echo "# YOLO26-depth w8a8 quantized on test-data/calib-mixed (12 NYU + 8 night-market + 4 daylight market-street frames)"
$PY scripts/range_check.py --backend htp --models \
    "$M/mixedcalib/yolo26n-depth_576x768_w8a8.tflite" "$M/mixedcalib/yolo26m-depth_576x768_w8a8.tflite" 2>&1 \
    | grep -vE "Completed stage|Starting stage|rpcmem|^ *\[|^INFO|^WARNING|=====|spill_|fill_|_total_bytes"
for m in yolo26n yolo26m; do
    $PY scripts/predict_frames.py --model "$M/mixedcalib/${m}-depth_576x768_w8a8.tflite" \
        --name "${m}_w8a8mixed_npu" > /dev/null 2>&1
done
} > results/range_check_mixedcalib.log

{
echo "# DDR spill and fill per inference, as the QNN delegate prints them while it prepares each graph"
echo "# from scripts/range_check.py --count 1 --sources test-data/road-traffic-lights.mp4, one model at a time   ($(stamp), IQ-9075, QAIRT $(cat /etc/qairt-version 2>/dev/null || echo 2.46))"
printf "%-32s%12s%12s   MB (bytes / 1e6)\n" model spill fill
for m in dav2s_518x392_float dav2s_518x392_w8a8 dav2s_518x518_float dav2s_518x518_w8a8 \
         da3_518x518_float da3_518x518_w8a8 yolo26n-depth_576x768_float yolo26n-depth_576x768_w8a8 \
         yolo26m-depth_576x768_float yolo26m-depth_576x768_w8a8; do
    $PY scripts/range_check.py --count 1 --sources test-data/road-traffic-lights.mp4 \
        --models "$M/$m.tflite" 2>&1 | tr '\r' '\n' \
        | awk -v n="$m" -F= '/^spill_bytes/{s=$2} /^fill_bytes/{f=$2} END{if (s == "") printf "%-32s%12s\n", n, "failed"
                                 else printf "%-32s%12.1f%12.1f\n", n, s/1e6, f/1e6}'
done
} > results/ddr_spill.log

{
echo "# delegate option {\"log_level\": \"error\"} on the QNN TFLite delegate   ($(stamp), IQ-9075)"
$PY - <<'PYEOF' 2>&1 | grep -E "terminate|invalid_argument|what\(\)|loaded" | head -5
from ai_edge_litert.interpreter import load_delegate
load_delegate("/usr/lib/libQnnTFLiteDelegate.so", options={"backend_type": "htp", "log_level": "error"})
print("loaded")
PYEOF
echo "exit status: ${PIPESTATUS[0]}"
} > results/delegate_stoi.log
echo done
