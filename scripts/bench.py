#!/usr/bin/env python3
"""Timed benchmark: one model on one backend, 5 warm-up runs, 50 timed runs; mean, p50, p90.

Two numbers per config, because they answer different questions and diverge the
moment the model stops being the bottleneck:

  * **invoke** is the model alone, which is what a latency table should compare.
  * **end-to-end** adds the resize, the color conversion and the percentile
    normalize the display actually needs. Host work does not accelerate, so the
    NPU's advantage is usually *larger* end to end than the model timing implies.

Timed with a real frame rather than random noise: random input is fine for
average-case arithmetic but it is not what the model will see, and it makes the
correctness column meaningless.

Pin the governor before running and restore it after (bench_all.sh does both):

    sudo cpupower frequency-set -g performance

    ./venv/bin/python scripts/bench.py --model models/<m>.tflite \\
        --backend htp --label "YOLO26n-depth w8a8 NPU"
"""

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from depth_common import DepthModel

LOG = Path("results/bench_sweeps.csv")   # every run; bench_median.py picks bench_log.csv from it


def read_governor() -> str:
    path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--backend", required=True, choices=["cpu", "htp", "gpu"])
    p.add_argument("--label", required=True, help="row label for the results table")
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--threads", type=int, default=8, help="CPU backend only")
    p.add_argument("--frame", default="test-data/bench-frame.png")
    p.add_argument("--perf-mode", default=None,
                   help='NPU only: htp_performance_mode, e.g. "1"; default leaves it out')
    args = p.parse_args()

    frame = cv2.imread(args.frame)
    if frame is None:
        raise SystemExit(f"cannot read {args.frame}")

    model = DepthModel(args.model, backend=args.backend, threads=args.threads,
                       htp_performance_mode=args.perf_mode)
    x = model.preprocess(frame)

    # The first invoke on the NPU carries graph preparation, seconds for a float
    # model. Warm up past it or the timings are meaningless.
    t0 = time.perf_counter()
    model.invoke(x)
    first_ms = (time.perf_counter() - t0) * 1000
    for _ in range(args.warmup):
        model.invoke(x)

    # Three costs, separated, because they are three different claims:
    #
    #   invoke   the interpreter's own invoke() and nothing else. This is what
    #            AI Hub's profile reports, so it is the only figure that can
    #            honestly be compared against one.
    #   model    invoke plus set_tensor/get_tensor. Copying a multi-megabyte
    #            output tensor out through the Python binding is not inference,
    #            but you cannot avoid paying it, so it belongs in a deploy guide.
    #   end2end  the above plus resize, color conversion and normalize.
    invoke_ms, model_ms = [], []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        _, pure_ms = model.invoke(x)
        model_ms.append((time.perf_counter() - t0) * 1000)
        invoke_ms.append(pure_ms)

    end_to_end_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        raw, _ = model.invoke(model.preprocess(frame))
        model.to_nearness(raw)
        end_to_end_ms.append((time.perf_counter() - t0) * 1000)

    inv = np.array(invoke_ms)
    mdl, e2e = np.array(model_ms), np.array(end_to_end_ms)
    mean, p50, p90 = float(inv.mean()), float(np.median(inv)), float(np.percentile(inv, 90))
    model_mean, e2e_mean = float(mdl.mean()), float(e2e.mean())
    e2e_p50 = float(np.median(e2e))
    governor = read_governor()
    perf = "" if args.backend != "htp" else (args.perf_mode or "default")

    print(f"{args.label}")
    print(f"  invoke     : mean {mean:7.2f} ms  p50 {p50:7.2f}  p90 {p90:7.2f}  "
          f"{1000 / mean:6.1f} FPS")
    print(f"  + tensor IO: mean {model_mean:7.2f} ms  "
          f"{1000 / model_mean:6.1f} FPS  (copies add {model_mean - mean:.2f} ms)")
    print(f"  end-to-end : mean {e2e_mean:7.2f} ms  p50 {e2e_p50:7.2f}  "
          f"{1000 / e2e_mean:6.1f} FPS  (host adds {e2e_mean - model_mean:.2f} ms)")
    print(f"  first invoke {first_ms:.0f} ms (graph preparation), "
          f"governor {governor}" + (f", htp_performance_mode {perf}" if perf else ""))

    if governor != "performance":
        print("  WARNING: governor is not 'performance', timings will be noisy")

    LOG.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["date", "label", "model", "backend", "threads", "htp_performance_mode",
                        "input", "layout", "runs", "invoke_mean_ms", "invoke_p50_ms",
                        "invoke_p90_ms", "invoke_fps", "with_tensor_io_mean_ms",
                        "end_to_end_mean_ms", "end_to_end_p50_ms", "end_to_end_fps",
                        "first_invoke_ms", "governor"])
        w.writerow([datetime.now(timezone.utc).isoformat(), args.label,
                    os.path.basename(args.model), args.backend,
                    args.threads if args.backend == "cpu" else "", perf,
                    f"{model.width}x{model.height}", model.layout, args.runs,
                    f"{mean:.2f}", f"{p50:.2f}", f"{p90:.2f}", f"{1000 / mean:.1f}",
                    f"{model_mean:.2f}", f"{e2e_mean:.2f}", f"{e2e_p50:.2f}",
                    f"{1000 / e2e_mean:.1f}", f"{first_ms:.0f}", governor])

if __name__ == "__main__":
    main()
