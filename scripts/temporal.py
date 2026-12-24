#!/usr/bin/env python3
"""Frame-to-frame stability, measured on the board with the deployed graph.

Static accuracy cannot answer the question that decides a live application: does
the depth map sit still? A slice at a slightly wrong depth looks fine. A slice
that flickers looks broken.

The clip is a locked-off camera on a still room, so the scene contributes almost
nothing and what changes between frames is sensor noise. Every model sees the
same frames, so this measures how much each one *amplifies* that fixed input
jitter into depth instability.

Reported per consecutive pair:
  drift  mean |change| in normalized nearness
  churn  fraction of slicer-band pixels that flip in or out

The control line matters as much as the numbers: it reports the input's own
frame-to-frame change, so a reader can see the models are being fed the same
noise and are responding to it differently.

    ./venv/bin/python scripts/temporal.py --model models/<m>.tflite \\
        --source test-data/room-empty-static.mp4 --backend htp
"""

import argparse

import cv2
import numpy as np

from depth_common import DepthModel

SLICER_PLANE, SLICER_BAND = 0.5, 0.12
COMPARE_SIZE = (518, 392)  # one grid for every model; churn is grid-dependent


def read_consecutive(source: str, count: int, stride: int, skip: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(source)
    frames, idx = [], 0
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= skip and (idx - skip) % stride == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    if len(frames) < 2:
        raise SystemExit(f"could not read 2+ frames from {source}")
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--source", default="test-data/room-empty-static.mp4")
    p.add_argument("--backend", default="htp", choices=["cpu", "htp"])
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--skip", type=int, default=30,
                   help="frames discarded at the start, past any exposure settling")
    p.add_argument("--label", default=None)
    args = p.parse_args()

    frames = read_consecutive(args.source, args.frames, args.stride, args.skip)
    model = DepthModel(args.model, backend=args.backend)

    w, h = COMPARE_SIZE
    near = []
    for frame in frames:
        raw, _ = model.invoke(model.preprocess(frame))
        near.append(cv2.resize(model.to_nearness(raw), (w, h),
                               interpolation=cv2.INTER_AREA))

    drifts, churns = [], []
    for a, b in zip(near, near[1:]):
        drifts.append(float(np.abs(a - b).mean()))
        ma = np.abs(a - SLICER_PLANE) < SLICER_BAND / 2
        mb = np.abs(b - SLICER_PLANE) < SLICER_BAND / 2
        union = np.logical_or(ma, mb).sum()
        churns.append(float(np.logical_xor(ma, mb).sum() / union) if union else 0.0)

    # What the models are reacting to. Identical for all of them, by
    # construction, which is what makes the churn figures comparable.
    grey = [cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    input_change = float(np.mean([np.abs(a - b).mean() for a, b in zip(grey, grey[1:])]))

    label = args.label or args.model.rsplit("/", 1)[-1]
    print(f"{label}  ({args.backend}, {len(frames)} frames, stride {args.stride}, "
          f"{w}x{h})")
    print(f"  drift  {np.mean(drifts):.4f}   mean |delta nearness| between frames")
    print(f"  churn  {np.mean(churns):.1%}   slicer pixels flipping per frame")
    print(f"  input  {input_change:.2f}/255 mean pixel change (the shared noise floor)")


if __name__ == "__main__":
    main()
