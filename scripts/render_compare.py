#!/usr/bin/env python3
"""Render what each model actually sees, then stitch them side by side.

Numbers say Depth Anything resolves fine structure better. This shows it: the
same frame through every model, in the same colormap, with each one's measured
latency in its own corner. A reader can decide from the picture whether the
accuracy gap is one they care about, which is not something a spearman
coefficient will ever settle for them.

Two outputs per source:

  <source>__<model>.mp4   one video per model, full frame, so a model can be
                          looked at on its own rather than as a thumbnail
  <source>__grid.mp4      camera plus every model in one frame, for the guide

Each model runs the whole clip on its own, one delegate load per model rather
than per frame, and the grid is composed afterwards from the results. Rendering
five models into one pass would mean five graph preparations per frame and a
latency readout that measured the harness instead of the model.

    ./venv/bin/python scripts/render_compare.py \\
        --source test-data/market-crowd.mp4 --models models/a.tflite models/b.tflite
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from depth_common import DepthModel
from modes import colorize

FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_H = 30
FOURCC = cv2.VideoWriter_fourcc(*"mp4v")   # avc1 segfaults board OpenCV


NAMES = {"dav2s": "Depth Anything V2-S", "da3": "Depth Anything V3-S",
         "yolo26n": "YOLO26n-depth", "yolo26m": "YOLO26m-depth"}
PRECISIONS = ("float", "w8a8", "w8a16")


def pretty(model_path: str) -> str:
    """models/yolo26n-depth_576x768_w8a8.tflite -> YOLO26n-depth w8a8 576x768.

    Any part of the stem that is not the family, the size or the precision is
    kept and appended. Two builds that differ only in calibration data have to
    end up with different captions, or a comparison sheet quietly labels them
    identically and the reader cannot tell which pane is which.
    """
    stem = Path(model_path).stem.replace("-depth", "")
    parts = stem.split("_")
    family = parts[0]
    size = next((p for p in parts if "x" in p), "")
    precision = next((p for p in parts if p in PRECISIONS), "")
    extra = [p for p in parts[1:] if p != size and p not in PRECISIONS]
    label = f"{NAMES.get(family, family)} {precision} {size}".strip()
    return f"{label} ({' '.join(extra)})" if extra else label


def banner(img: np.ndarray, left: str, right: str = "") -> np.ndarray:
    bar = np.full((LABEL_H, img.shape[1], 3), 20, np.uint8)
    cv2.putText(bar, left, (8, 21), FONT, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    if right:
        (tw, _), _ = cv2.getTextSize(right, FONT, 0.55, 1)
        cv2.putText(bar, right, (img.shape[1] - tw - 8, 21), FONT, 0.55,
                    (120, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def read_frames(source: str, limit: int, stride: int) -> list[np.ndarray]:
    if not source.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        img = cv2.imread(source)
        if img is None:
            raise SystemExit(f"cannot read {source}")
        return [img]
    cap = cv2.VideoCapture(source)
    frames, idx = [], 0
    while limit <= 0 or len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    if not frames:
        raise SystemExit(f"no frames in {source}")
    return frames


def run_model(model_path: str, backend: str, frames: list[np.ndarray],
              cell: tuple[int, int], colormap: str) -> tuple[list[np.ndarray], float]:
    """Every frame through one model. Returns the colored maps and median ms."""
    model = DepthModel(model_path, backend=backend)
    model.invoke(model.preprocess(frames[0]))          # absorb graph preparation

    maps, times = [], []
    for frame in frames:
        t0 = time.perf_counter()
        raw, _ = model.invoke(model.preprocess(frame))
        times.append((time.perf_counter() - t0) * 1000)
        heat = colorize(model.to_nearness(raw), colormap)
        maps.append(cv2.resize(heat, cell, interpolation=cv2.INTER_LINEAR))
    return maps, float(np.median(times))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--backend", default="htp", choices=["cpu", "htp"])
    p.add_argument("--out-dir", default="results/compare")
    p.add_argument("--name", default=None, help="defaults to the source stem")
    p.add_argument("--frames", type=int, default=150, help="0 = whole clip")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--cell-width", type=int, default=640)
    p.add_argument("--columns", type=int, default=3)
    p.add_argument("--colormap", default="inferno")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--no-grid", action="store_true")
    args = p.parse_args()

    frames = read_frames(args.source, args.frames, args.stride)
    name = args.name or Path(args.source).stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    h, w = frames[0].shape[:2]
    cw = args.cell_width
    ch = int(round(cw * h / w))
    cell = (cw, ch)
    is_video = len(frames) > 1
    print(f"{name}: {len(frames)} frame(s) {w}x{h} -> cells {cw}x{ch}")

    panels: list[tuple[str, list[np.ndarray], float]] = []
    for path in args.models:
        label = pretty(path)
        print(f"  {label} ...", end="", flush=True)
        maps, ms = run_model(path, args.backend, frames, cell, args.colormap)
        print(f" {ms:.1f} ms/frame")
        panels.append((label, maps, ms))

        stamp = f"{ms:.0f} ms   {1000 / ms:.0f} FPS"
        target = out_dir / f"{name}__{Path(path).stem}.{'mp4' if is_video else 'png'}"
        if is_video:
            writer = cv2.VideoWriter(str(target), FOURCC, args.fps,
                                     (cw, ch + LABEL_H))
            for m in maps:
                writer.write(banner(m, label, stamp))
            writer.release()
        else:
            cv2.imwrite(str(target), banner(maps[0], label, stamp))
        print(f"    wrote {target}")

    if args.no_grid:
        return

    # Camera first, then the models, laid out in row-major order. A blank cell
    # pads the last row so np.vstack gets equal widths.
    cam = [cv2.resize(f, cell, interpolation=cv2.INTER_LINEAR) for f in frames]
    cells = [("camera", cam, None)] + panels
    cols = args.columns
    rows = (len(cells) + cols - 1) // cols
    blank = np.zeros((ch + LABEL_H, cw, 3), np.uint8)

    grid_path = out_dir / f"{name}__grid.{'mp4' if is_video else 'png'}"
    writer = None
    if is_video:
        writer = cv2.VideoWriter(str(grid_path), FOURCC, args.fps,
                                 (cw * cols, (ch + LABEL_H) * rows))

    for i in range(len(frames)):
        tiles = []
        for label, maps, ms in cells:
            stamp = "" if ms is None else f"{ms:.0f} ms   {1000 / ms:.0f} FPS"
            tiles.append(banner(maps[i], label, stamp))
        while len(tiles) < rows * cols:
            tiles.append(blank)
        frame = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols])
                           for r in range(rows)])
        if writer is not None:
            writer.write(frame)
        else:
            cv2.imwrite(str(grid_path), frame)

    if writer is not None:
        writer.release()
    print(f"  wrote {grid_path}")


if __name__ == "__main__":
    main()
