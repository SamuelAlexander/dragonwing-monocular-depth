#!/usr/bin/env python3
"""Prove the NPU computes the same depth map the CPU does.

A delegate can load cleanly, run fast, and return confident-looking garbage.
It is tempting to assume that the QNN delegate changes where the graph runs, not
what it computes, and to score a model on whichever machine is handy. That holds
for the float models tested here and fails for the quantized ones, which is why the
guide's accuracy tables are scored on the NPU's own output. This script is the
test.

Agreement is reported in three ways because they fail differently. Absolute
error catches a broken graph; correlation catches a subtly wrong one; the
nearness error is what actually reaches the display and the accuracy tables.

    ./venv/bin/python scripts/verify_npu.py --model models/<model>.tflite \\
        --frames test-data/room-desk.mp4
"""

import argparse

import cv2
import numpy as np

from depth_common import DepthModel


def sample_frames(source: str, count: int) -> list[np.ndarray]:
    """Evenly spaced frames from a video, or a single still image."""
    if not source.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        img = cv2.imread(source)
        if img is None:
            raise SystemExit(f"cannot read {source}")
        return [img]

    cap = cv2.VideoCapture(source)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / count))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {source}")
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--frames", required=True, help="video file or still image")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--backend", default="htp")
    args = p.parse_args()

    frames = sample_frames(args.frames, args.count)
    print(f"{len(frames)} frame(s) from {args.frames}\n")

    cpu = DepthModel(args.model, backend="cpu")
    print(f"model  : {args.model}")
    print(f"input  : {cpu.width}x{cpu.height} {cpu.layout}")
    print(f"output : {cpu.outp['shape']} ({cpu.orientation})\n")

    npu = DepthModel(args.model, backend=args.backend)

    worst = {"corr": 1.0, "near": 0.0, "p99": 0.0, "frac": 0.0}
    for i, frame in enumerate(frames):
        x = cpu.preprocess(frame)
        a, _ = cpu.invoke(x)
        b, _ = npu.invoke(x)

        # Percentiles, not the max. A handful of disagreeing pixels and a
        # uniformly wrong map produce the same max and mean very different
        # things for whether off-board scoring is valid.
        diff = np.abs(a - b)
        rng = max(float(a.max() - a.min()), 1e-9)
        p50, p95, p99 = (float(np.percentile(diff, q)) / rng for q in (50, 95, 99))
        frac = float((diff / rng > 0.05).mean())
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        near_err = float(np.abs(cpu.to_nearness(a) - npu.to_nearness(b)).mean())

        worst["corr"] = min(worst["corr"], corr)
        worst["near"] = max(worst["near"], near_err)
        worst["p99"] = max(worst["p99"], p99)
        worst["frac"] = max(worst["frac"], frac)

        print(f"  frame {i}: |diff|/range p50 {p50:.4f} p95 {p95:.4f} p99 {p99:.4f}  "
              f"{frac:6.2%} of pixels >5%  corr {corr:.6f}  nearness {near_err:.4f}")

    print(f"\nworst over {len(frames)} frames: p99 {worst['p99']:.4f}  "
          f"{worst['frac']:.2%} of pixels >5%  corr {worst['corr']:.6f}  "
          f"nearness {worst['near']:.4f}")

    # A quantized graph run through two different backends is never bit
    # identical, so the question is not "any difference" but "enough difference
    # to move a published number". The nearness error is the one that decides
    # that, because nearness is what both the accuracy tables and the display
    # actually consume.
    if worst["corr"] > 0.999 and worst["near"] < 0.01:
        verdict = "MATCH: safe to score this model off-board"
    elif worst["corr"] > 0.98 and worst["near"] < 0.05:
        verdict = ("CLOSE: structure agrees, but off-board numbers will be "
                   "slightly optimistic for this model, so label them")
    else:
        verdict = "DIVERGENT: score this model on the board, not off it"
    print(verdict)


if __name__ == "__main__":
    main()
