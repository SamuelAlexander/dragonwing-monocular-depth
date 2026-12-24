#!/usr/bin/env python3
"""Render the comparison the metrics only describe.

Two sheets:

  depth.png   RGB, ground truth, then each model, all through the same
              percentile normalization and colormap the demo uses.
  slicer.png  the slicer's mask at plane 0.5, band 0.12, per model, with the
              ground-truth mask outlined in lime green. "Slicer IoU 12% vs 33%" is
              abstract; a slice that grabs a whole wall is not.

Orientation comes from each prediction set's meta.json, never from its name. An
earlier version of this script matched on a name prefix, sent a quantized Depth
Anything set down the depth branch, and rendered it inside out.

    ./venv/bin/python scripts/visual.py --frames 00016,00018,00029 \
        --models dav2s_float_npu,dav2s_w8a8_npu,da3_float_npu,yolo26n_w8a8_npu,yolo26m_w8a8_npu
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import brand_mark as B
import brand_tokens as T

from score import CROP, GT_MAX, GT_MIN, SLICER_BAND, SLICER_PLANE, depth_to_disparity, normalize

LABEL_H = 52
PAD = 12
PRETTY = {  # prediction set -> label a reader sees
    "dav2s_float_npu": "Depth Anything V2-S float", "dav2s_w8a8_npu": "Depth Anything V2-S w8a8",
    "da3_float_npu": "Depth Anything V3-S float", "da3_w8a8_npu": "Depth Anything V3-S w8a8",
    "yolo26n_float_npu": "YOLO26n-depth float", "yolo26n_w8a8_npu": "YOLO26n-depth w8a8",
    "yolo26m_float_npu": "YOLO26m-depth float", "yolo26m_w8a8_npu": "YOLO26m-depth w8a8",
}


def label_bar(width: int, text: str, height: int = LABEL_H) -> np.ndarray:
    """A tile's label: bone Montserrat Bold on a petrol bar (BGR), shrunk to fit the width."""
    bar = Image.new("RGB", (width, height), T.PANEL)
    size = round(height * 0.52)
    while size > 8 and ImageFont.truetype(T.FONT["Bold"], size).getlength(text) > width - 2 * PAD:
        size -= 1
    ImageDraw.Draw(bar).text((PAD, height / 2), text, font=ImageFont.truetype(T.FONT["Bold"], size),
                             fill=T.TEXT, anchor="lm")
    return cv2.cvtColor(np.asarray(bar), cv2.COLOR_RGB2BGR)


def label(img: np.ndarray, text: str) -> np.ndarray:
    return np.vstack([label_bar(img.shape[1], text), img])


def heat(nearness: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((nearness * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def slicer_view(nearness: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """What the mode draws: dim base, lit slice, plus the truth outlined."""
    mask = np.abs(nearness - SLICER_PLANE) < SLICER_BAND / 2
    out = (heat(nearness) * 0.22).astype(np.uint8)
    cv2.copyTo(heat(nearness), mask.astype(np.uint8), out)
    edge = cv2.morphologyEx(gt_mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                            np.ones((3, 3), np.uint8))
    out[edge > 0] = (78, 242, 198)  # yellow-green (the footage set's lime, BGR) = where ground truth puts the slice
    return out


def to_nearness(pred: np.ndarray, inverse: bool) -> np.ndarray:
    if inverse:
        return normalize(pred)
    return normalize(depth_to_disparity(pred))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="00016,00018,00029")
    p.add_argument("--models", default=None,
                   help="comma-separated prediction set names; default is all")
    p.add_argument("--pred", default="results/pred")
    p.add_argument("--rgb", default="test-data/nyu-rgb")
    p.add_argument("--gt", default="test-data/nyu-gt")
    p.add_argument("--out", default="images")
    p.add_argument("--scale", type=float, default=0.5)
    args = p.parse_args()

    pred_root = Path(args.pred)
    names = (args.models.split(",") if args.models else
             sorted(d.name for d in pred_root.iterdir() if d.is_dir()))

    orientation = {}
    for name in names:
        meta_path = pred_root / name / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"{name} has no meta.json; re-run predict_frames.py")
        orientation[name] = json.loads(meta_path.read_text())["inverse"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    depth_rows, slicer_rows = [], []

    for stem in args.frames.split(","):
        rgb = cv2.imread(f"{args.rgb}/{stem}.png")[CROP]
        gt = np.clip(np.load(f"{args.gt}/{stem}.npy")[CROP].astype(np.float64),
                     GT_MIN, GT_MAX)
        near_gt = normalize(1.0 / gt)
        gt_mask = np.abs(near_gt - SLICER_PLANE) < SLICER_BAND / 2

        depth_cells = [label(rgb, f"NYU {stem}"),
                       label(heat(near_gt), "ground truth")]
        slicer_cells = [label(rgb, f"NYU {stem}"),
                        label(slicer_view(near_gt, gt_mask), "ground truth")]

        for name in names:
            pred = np.load(pred_root / name / f"{stem}.npy")[CROP].astype(np.float64)
            near = to_nearness(pred, orientation[name])
            depth_cells.append(label(heat(near), PRETTY.get(name, name)))
            slicer_cells.append(label(slicer_view(near, gt_mask), PRETTY.get(name, name)))

        depth_rows.append(np.hstack(depth_cells))
        slicer_rows.append(np.hstack(slicer_cells))

    for fname, rows in (("compare-depth.png", depth_rows),
                        ("compare-slicer.png", slicer_rows)):
        sheet = np.vstack(rows)
        scaled = cv2.resize(sheet, None, fx=args.scale, fy=args.scale,
                            interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / fname), B.mark(scaled, "tr"))   # top-right: dark, clear of the slices and labels
        print(f"wrote {out / fname}  ({sheet.shape[1]}x{sheet.shape[0]} -> "
              f"{scaled.shape[1]}x{scaled.shape[0]})")


if __name__ == "__main__":
    main()
