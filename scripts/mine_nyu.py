#!/usr/bin/env python3
"""Score two float models on every NYU frame in the fetched slice, then picture
the frames they read best and the frames that fool them.

The guide's accuracy tables use 24 frames. The 200 MB slice that
fetch_assets.sh downloads holds 135 readable frames, some of them of the same
place. This script runs Depth
Anything V2-S and YOLO26m-depth (float, on the computer's CPU: the same graph
as on the NPU, without quantization) on all of them and records a per-frame
spearman against ground truth, inside the Eigen crop, as score.py does.

    ./scripts/fetch_assets.sh nyu        # keeps the .h5 files
    ./venv/bin/python scripts/mine_nyu.py --src test-data/nyu-src/h5 \
        > results/nyu_rooms_perframe.log

Writes images/nyu-truth-vs-model.png: two frames both models read well, then
the two frames that fool them most, each as camera | ground truth | model | model.

    ./venv/bin/python scripts/mine_nyu.py --relabel results/nyu_rooms_perframe.log

redraws only the label bars of the existing picture (a brand change) from the frames and
scores that log recorded, without the dataset or the models.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import brand_mark as B
from score import CROP, GT_MAX, GT_MIN, depth_to_disparity, normalize, spearman
from visual import LABEL_H, heat, label, label_bar

MODELS = {
    "Depth Anything V2-S": "models/dav2s_518x392_float.tflite",
    "YOLO26m-depth": "models/yolo26m-depth_576x768_float.tflite",
}
GT_SIZE = (640, 480)


PANE = (480, 360)


def relabel(log: str, out: str) -> None:
    """Repaint the label bars of the existing picture from the log's pictured frames and scores."""
    names = list(MODELS)
    lines = open(log).read().splitlines()
    picks = next(ln for ln in lines if ln.startswith("pictured")).split(":")[1].split()
    scores = {}
    for ln in lines:
        parts = ln.split()
        if len(parts) == 1 + len(names) and parts[0] in picks:
            scores[parts[0]] = dict(zip(names, map(float, parts[1:])))
    img = cv2.imread(out)
    w, h = PANE
    for r, stem in enumerate(picks):
        texts = [f"NYU frame {stem}", "Ground truth (Kinect)"] + [f"{n}  {scores[stem][n]:.2f}" for n in names]
        for c, t in enumerate(texts):
            y = r * (h + LABEL_H)
            img[y:y + LABEL_H, c * w:(c + 1) * w] = label_bar(w, t)
    cv2.imwrite(out, img)
    print(f"relabeled {out}: frames {' '.join(picks)}")


def nearness(model, raw: np.ndarray) -> np.ndarray:
    raw = cv2.resize(raw, GT_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float64)
    if model.inverse:
        return normalize(raw)
    return normalize(depth_to_disparity(raw))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", help="directory of NYU .h5 files")
    p.add_argument("--relabel", metavar="LOG", help="only redraw the label bars, from this log")
    p.add_argument("--out", default="images/nyu-truth-vs-model.png")
    p.add_argument("--threads", type=int, default=4, help="per model; the two run side by side")
    args = p.parse_args()
    if args.relabel:
        relabel(args.relabel, args.out)
        return
    if not args.src:
        p.error("--src is required")
    import h5py
    from depth_common import DepthModel

    models = {n: DepthModel(m, backend="cpu", threads=args.threads) for n, m in MODELS.items()}
    pool = ThreadPoolExecutor(len(models))
    rows = []
    for path in sorted(Path(args.src).glob("*.h5")):
        try:
            with h5py.File(path, "r") as f:
                rgb = np.array(f["rgb"]).transpose(1, 2, 0)
                gt = np.array(f["depth"]).astype(np.float64)
        except OSError:
            continue   # the byte-range slice ends mid-file
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        near_gt = normalize(1.0 / np.clip(gt, GT_MIN, GT_MAX))
        nears, scores = {}, {}
        # the two models run side by side: each has its own interpreter
        raws = pool.map(lambda m: m.invoke(m.preprocess(bgr))[0], models.values())
        for (name, m), raw in zip(models.items(), raws):
            nears[name] = nearness(m, raw)
            scores[name] = spearman(nears[name][CROP], near_gt[CROP])
        rows.append((path.stem, bgr, near_gt, nears, scores))

    names = list(MODELS)
    print(f"# Per-frame spearman vs NYU Depth V2 ground truth, float models on the Mac CPU")
    print(f"# ./venv/bin/python scripts/mine_nyu.py --src <the .h5 files from the slice>")
    print(f"# {len(rows)} frames (every readable file in the fetched 200 MB slice), Eigen crop\n")
    print(f"{'frame':8s} " + " ".join(f"{n:>20s}" for n in names))
    for stem, _, _, _, s in rows:
        print(f"{stem:8s} " + " ".join(f"{s[n]:20.3f}" for n in names))
    for n in names:
        v = np.array([r[4][n] for r in rows])
        print(f"\n{n}: median {np.median(v):.3f}, worst {v.min():.3f}, "
              f"frames below 0.8: {(v < 0.8).sum()} of {len(v)}")

    both = sorted(rows, key=lambda r: -min(r[4].values()))
    worst = sorted(rows, key=lambda r: min(r[4].values()))
    picks = both[:2] + worst[:2]
    print("\npictured (best two by the weaker model, then worst two): "
          + " ".join(r[0] for r in picks))

    def pane(img, text):
        return label(cv2.resize(img, (480, 360), interpolation=cv2.INTER_AREA), text)

    grid = []
    for stem, bgr, near_gt, nears, s in picks:
        cells = [pane(bgr, f"NYU frame {stem}"), pane(heat(near_gt), "Ground truth (Kinect)")]
        cells += [pane(heat(nears[n]), f"{n}  {s[n]:.2f}") for n in names]
        grid.append(np.hstack(cells))
    cv2.imwrite(args.out, B.mark(np.vstack(grid), "bl"))   # bottom-left: the camera photo's floor, off the depth panes
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
