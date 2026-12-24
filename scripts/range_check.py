#!/usr/bin/env python3
"""How far can each model actually see?

Found while looking at the rendered comparisons rather than the tables: on an
outdoor street scene the YOLO26-depth panes come out almost entirely black. That
turned out not to be a display problem. The model saturates: past roughly ten
meters it returns one constant value for everything, so the whole background
collapses onto a single depth.

No indoor benchmark can show this. NYU Depth V2 is clipped to 10 m by the
Kinect that recorded it, so a model that cannot see past 11 m scores exactly as
well as one that can see to infinity.

This reports, per model per scene, what fraction of the frame is pinned within
0.5% of the model's own maximum. A model with real long-range detail sits near
zero. A saturated one does not.

    ./venv/bin/python scripts/range_check.py --models models/*.tflite
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from depth_common import DepthModel

TOLERANCE = 0.005   # within 0.5% of the model's own max counts as pinned


def frames_from(source: str, count: int) -> list[np.ndarray]:
    if not source.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        img = cv2.imread(source)
        if img is None:
            raise SystemExit(f"cannot read {source}")
        return [img]
    cap = cv2.VideoCapture(source)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / count))
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--sources", nargs="+", default=[
        "test-data/room-empty-static.mp4",
        "test-data/market-crowd.mp4",
        "test-data/road-traffic-lights.mp4",
    ])
    p.add_argument("--backend", default="htp")
    p.add_argument("--count", type=int, default=5)
    args = p.parse_args()

    scenes = {Path(s).stem: frames_from(s, args.count) for s in args.sources}

    header = f"{'model':34s}" + "".join(f"{n[:20]:>22s}" for n in scenes)
    print(header)
    print(f"{'':34s}" + "".join(f"{'far value':>12s}{'% pinned':>10s}"
                                for _ in scenes))
    print("-" * len(header))

    for path in args.models:
        model = DepthModel(path, backend=args.backend)
        row = f"{Path(path).stem[:33]:34s}"
        for frames in scenes.values():
            pinned, far = [], []
            for frame in frames:
                raw, _ = model.invoke(model.preprocess(frame))
                # "Far" is the model's maximum for a depth model, its minimum
                # for an inverse-depth one. Either way it is the value the
                # background should be spread out below, not stacked on.
                limit = float(raw.min()) if model.inverse else float(raw.max())
                span = max(abs(limit), 1e-6)
                pinned.append(float((np.abs(raw - limit) <= span * TOLERANCE).mean()))
                far.append(limit)
            row += f"{np.mean(far):12.2f}{np.mean(pinned) * 100:9.1f}%"
        print(row)

    print(f"""
'far value' is the model's own extreme output, in whatever units it emits.
'% pinned' is the share of the frame within {TOLERANCE:.1%} of it.

The two families pin for different reasons, and the difference matters more than
the percentage does:

  Depth Anything emits inverse depth, so its far extreme is 0, which is the
  honest representation of "past my range". It stops telling far things apart
  while the near and mid field keep full gradient.

  YOLO26-depth emits meters, so its far extreme is a specific finite distance.
  Outdoors that distance is mid-field, so everything beyond it collapses onto
  one wrong number rather than onto infinity.""")


if __name__ == "__main__":
    main()
