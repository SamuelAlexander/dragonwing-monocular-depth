#!/usr/bin/env bash
# Benchmark every model config, with the CPU governor pinned for the duration.
#
# The governor matters more than it looks: on schedutil the cores ramp up and
# down during a run, and the same model can read 20% apart between two
# back-to-back invocations. Pin it, measure, put it back.
#
#   ./scripts/bench_all.sh          the CPU rows once, the NPU rows five times
#   ./scripts/bench_all.sh npu 4    only the NPU rows, four more sweeps on top of your own
#
# A full run starts a new results/bench_sweeps.csv and keeps the old one beside it. So does
# an NPU-only run while that file still holds the guide's own runs, as it does in a fresh
# clone, so the middle run is never picked from two people's measurements.
#
# At the delegate's default clock the same model can read 11% apart between two runs on the
# NPU, so each NPU config is timed once per sweep, the sweeps follow each other, and
# scripts/bench_median.py publishes the middle run. Every run lands in
# results/bench_sweeps.csv, the published rows in results/bench_log.csv.
# Runs on the board, from the project root.
set -euo pipefail

PY=./venv/bin/python
WHAT=${1:-all}
SWEEPS=${2:-5}
GOV_PATH=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
ORIGINAL_GOV=$(cat "$GOV_PATH")

# Written straight to sysfs rather than through cpupower, which is not installed
# on this board. Every core has to be set, not just cpu0: they are independent
# files, and a run pinned on one core while the others ramp is worse than not
# pinning at all.
set_governor() {
    echo "$1" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
}

restore() {
    echo "restoring governor to ${ORIGINAL_GOV}"
    set_governor "${ORIGINAL_GOV}" || true
}
trap restore EXIT

echo "pinning governor to performance (was ${ORIGINAL_GOV})"
set_governor performance

# label|model|backend|threads
CONFIGS=(
    "DAv2-S float 518x392 NPU|models/dav2s_518x392_float.tflite|htp|8"
    "DAv2-S w8a8 518x392 NPU|models/dav2s_518x392_w8a8.tflite|htp|8"
    "DAv2-S float 518x518 NPU|models/dav2s_518x518_float.tflite|htp|8"
    "DAv2-S w8a8 518x518 NPU|models/dav2s_518x518_w8a8.tflite|htp|8"
    "DAv2-S w8a8 518x392 CPU 8t|models/dav2s_518x392_w8a8.tflite|cpu|8"
    "DAv2-S w8a8 518x392 CPU 1t|models/dav2s_518x392_w8a8.tflite|cpu|1"
    "DA3-S float 518x518 NPU|models/da3_518x518_float.tflite|htp|8"
    "DA3-S w8a8 518x518 NPU|models/da3_518x518_w8a8.tflite|htp|8"
    "DA3-S w8a8 518x518 CPU 8t|models/da3_518x518_w8a8.tflite|cpu|8"
    "YOLO26n-depth float 576x768 NPU|models/yolo26n-depth_576x768_float.tflite|htp|8"
    "YOLO26n-depth w8a8 576x768 NPU|models/yolo26n-depth_576x768_w8a8.tflite|htp|8"
    "YOLO26n-depth w8a8 576x768 CPU 8t|models/yolo26n-depth_576x768_w8a8.tflite|cpu|8"
    "YOLO26n-depth w8a8 576x768 CPU 1t|models/yolo26n-depth_576x768_w8a8.tflite|cpu|1"
    "YOLO26m-depth float 576x768 NPU|models/yolo26m-depth_576x768_float.tflite|htp|8"
    "YOLO26m-depth w8a8 576x768 NPU|models/yolo26m-depth_576x768_w8a8.tflite|htp|8"
    "YOLO26m-depth w8a8 576x768 CPU 8t|models/yolo26m-depth_576x768_w8a8.tflite|cpu|8"
)

# The same three a reader would deploy, again with the NPU clocked up. Every
# row above leaves htp_performance_mode at the delegate's default.
PERF_CONFIGS=(
    "DAv2-S w8a8 518x392 NPU perf 1|models/dav2s_518x392_w8a8.tflite|htp|8"
    "YOLO26n-depth w8a8 576x768 NPU perf 1|models/yolo26n-depth_576x768_w8a8.tflite|htp|8"
    "YOLO26m-depth w8a8 576x768 NPU perf 1|models/yolo26m-depth_576x768_w8a8.tflite|htp|8"
)

run() {
    local label=$1 model=$2 backend=$3 threads=$4; shift 4
    if [[ ! -f "$model" ]]; then
        echo "SKIP ${label}: ${model} not present"
        return
    fi
    echo
    $PY scripts/bench.py --model "$model" --backend "$backend" \
        --threads "$threads" --label "$label" "$@" 2>&1 \
        | grep -vE "Completed stage|Starting stage|spill_|fill_|write_total|read_total|=====|rpcmem|^ *\[|^INFO|^WARNING"
}

sweep() {    # sweep <backend>: every config of that backend once
    for cfg in "${CONFIGS[@]}"; do
        IFS='|' read -r label model backend threads <<< "$cfg"
        [[ $backend == "$1" ]] && run "$label" "$model" "$backend" "$threads"
    done
    return 0
}

SWEEPS_CSV=results/bench_sweeps.csv
GUIDE_RUN=2026-12-24T03:32:45.349576    # the first row of the file this repository ships
if [[ -f $SWEEPS_CSV ]] && { [[ $WHAT == all ]] || grep -q "^$GUIDE_RUN" "$SWEEPS_CSV"; }; then
    OLD="results/bench_sweeps.before-$(date +%Y%m%d-%H%M%S).csv"
    mv "$SWEEPS_CSV" "$OLD"
    echo "kept the earlier runs in $OLD"
fi
[[ $WHAT == all ]] && sweep cpu
for ((n = 1; n <= SWEEPS; n++)); do
    echo; echo "== NPU sweep $n of $SWEEPS"
    sweep htp
    for cfg in "${PERF_CONFIGS[@]}"; do
        IFS='|' read -r label model backend threads <<< "$cfg"
        run "$label" "$model" "$backend" "$threads" --perf-mode 1
    done
done

echo
$PY scripts/bench_median.py
