#!/usr/bin/env python3
"""One frame, one model, all four modes, tiled.

The four modes exist because "is this depth map good enough" has no answer
without knowing what consumes it. Seeing them side by side on the same frame is
the fastest way to make that concrete: the heatmap and the flood look fine on
output the slicer visibly gets wrong.

    ./venv/bin/python scripts/render_modes.py \\
        --model models/dav2s_518x392_w8a8.tflite --source test-data/room-desk.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from depth_common import DepthModel
from modes import MODES

LABEL_H = 30
FONT = cv2.FONT_HERSHEY_SIMPLEX

BLURBS = {
    "heatmap": "every pixel, continuous",
    "slicer": "a thin plane, the strictest test",
    "flood": "everything farther than a set level",
    "sonar": "left/right occupancy, driven to audio",
}


def banner(img: np.ndarray, left: str, right: str) -> np.ndarray:
    bar = np.full((LABEL_H, img.shape[1], 3), 20, np.uint8)
    cv2.putText(bar, left, (8, 21), FONT, 0.6, (245, 245, 245), 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
    cv2.putText(bar, right, (img.shape[1] - tw - 8, 21), FONT, 0.5,
                (150, 150, 150), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--frame", type=int, default=180)
    p.add_argument("--backend", default="htp")
    p.add_argument("--out", default="images/demo-modes.jpg")
    p.add_argument("--cell-width", type=int, default=640)
    args = p.parse_args()

    if args.source.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        cap = cv2.VideoCapture(args.source)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"cannot read frame {args.frame} of {args.source}")
    else:
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"cannot read {args.source}")

    model = DepthModel(args.model, backend=args.backend)
    raw, _ = model.invoke(model.preprocess(frame))
    depth = cv2.resize(model.to_nearness(raw), (frame.shape[1], frame.shape[0]),
                       interpolation=cv2.INTER_LINEAR)

    cw = args.cell_width
    ch = int(round(cw * frame.shape[0] / frame.shape[1]))
    tiles = []
    for cls in MODES:
        mode = cls()
        # Sonar caches its occupancy against the array it last saw, and it needs
        # the levels computed before render draws the readout.
        mode.levels(depth)
        out = cv2.resize(mode.render(frame, depth), (cw, ch),
                         interpolation=cv2.INTER_AREA)
        tiles.append(banner(out, mode.name, BLURBS.get(mode.name, "")))

    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {args.out}  {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
