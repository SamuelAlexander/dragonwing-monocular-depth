#!/usr/bin/env python3
"""Which backend quantizes more faithfully, the CPU or the NPU?

`verify_npu.py` establishes that a quantized graph produces different output on
the CPU than on the Hexagon NPU. That alone does not say which one to believe,
and the answer decides something practical: whether a quantized model's accuracy
can be measured on a laptop, or only on the board.

The float model is the reference. Both backends agree on it to within 0.00% of
pixels, so it is the one thing here that is not in dispute. Each quantized
execution is then scored by how far it drifts from that reference:

  * NPU closer  -> the board is more faithful than off-board scoring implies,
                   and laptop numbers understate the deployed model.
  * CPU closer  -> off-board scoring flatters the model, and the board is worse
                   than the tables say.

Everything is compared in nearness space, after the same percentile normalizer
the accuracy tables and the display both use, because absolute output units are
not comparable across models and are not what anything consumes.

    ./venv/bin/python scripts/quant_fidelity.py \\
        --float models/<model>_float.tflite --quant models/<model>_w8a8.tflite \\
        --frames test-data/room-desk.mp4
"""

import argparse

import numpy as np

from depth_common import DepthModel
from verify_npu import sample_frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--float", dest="float_model", required=True)
    p.add_argument("--quant", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--count", type=int, default=5)
    args = p.parse_args()

    frames = sample_frames(args.frames, args.count)

    reference = DepthModel(args.float_model, backend="cpu")
    quant_cpu = DepthModel(args.quant, backend="cpu")
    quant_npu = DepthModel(args.quant, backend="htp")

    if (reference.width, reference.height) != (quant_cpu.width, quant_cpu.height):
        raise SystemExit("float and quantized models expect different input sizes; "
                         "compare like with like")

    print(f"reference : {args.float_model} (CPU float, {reference.layout})")
    print(f"quantized : {args.quant} ({quant_cpu.layout})")
    print(f"{len(frames)} frames from {args.frames}\n")

    cpu_errs, npu_errs, cross = [], [], []
    for i, frame in enumerate(frames):
        # Preprocess per model rather than once: the float and quantized builds
        # of the same architecture routinely disagree about NHWC vs NCHW, so a
        # tensor shaped for one is rejected (or silently misread) by the other.
        ref = reference.to_nearness(reference.invoke(reference.preprocess(frame))[0])
        a = quant_cpu.to_nearness(quant_cpu.invoke(quant_cpu.preprocess(frame))[0])
        b = quant_npu.to_nearness(quant_npu.invoke(quant_npu.preprocess(frame))[0])

        cpu_err = float(np.abs(a - ref).mean())
        npu_err = float(np.abs(b - ref).mean())
        cpu_errs.append(cpu_err)
        npu_errs.append(npu_err)
        cross.append(float(np.abs(a - b).mean()))

        closer = "NPU" if npu_err < cpu_err else "CPU"
        print(f"  frame {i}: quant-vs-float  CPU {cpu_err:.4f}  NPU {npu_err:.4f}  "
              f"-> {closer} closer")

    cpu_mean, npu_mean = float(np.mean(cpu_errs)), float(np.mean(npu_errs))
    print(f"\nmean error against float reference:")
    print(f"  quantized on CPU : {cpu_mean:.4f}")
    print(f"  quantized on NPU : {npu_mean:.4f}")
    print(f"  CPU vs NPU       : {float(np.mean(cross)):.4f}")

    if npu_mean < cpu_mean:
        print(f"\nNPU is {cpu_mean / max(npu_mean, 1e-9):.2f}x closer to float. "
              "Off-board scoring understates the deployed model.")
    else:
        print(f"\nCPU is {npu_mean / max(cpu_mean, 1e-9):.2f}x closer to float. "
              "Off-board scoring flatters the deployed model; score on the board.")


if __name__ == "__main__":
    main()
