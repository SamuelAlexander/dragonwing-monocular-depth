#!/usr/bin/env python3
"""Turn NYU Depth V2 val frames into RGB PNGs + ground-truth depth in meters.

A test set where everything sits within a meter or so of the camera is a poor
one: percentile normalization spreads that narrow range over the full 0-1 scale
and inflates every error figure. NYU Depth V2's official validation split (654
frames, the Eigen test split) is room-scale instead: indoor scenes at 0.5-10 m,
dense Kinect ground truth, and the benchmark Ultralytics quotes YOLO26-depth's
delta1 on.

Frames are ranked by depth *spread* and the widest are kept, because the whole
point of depth in an application is a room, not a desk.

    ./venv/bin/python scripts/prep_nyu.py --src <dir of .h5> --limit 24

The guide's 24 frames were ranked from the first 136 files of the mirror's
val-000000.tar. scripts/fetch_assets.sh fetches those bytes and passes the 24
names with --frames, so the set is the same however much of the tar you have.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

# Kinect's usable range. Outside this the "ground truth" is interpolation.
GT_MIN_M, GT_MAX_M = 0.5, 10.0


def spread(depth: np.ndarray) -> float:
    """p95-p5 depth range in meters — how much of a sweep the frame offers."""
    lo, hi = np.percentile(depth, 5), np.percentile(depth, 95)
    return float(hi - lo)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="directory of NYU .h5 files")
    p.add_argument("--out", default="test-data", help="writes nyu-rgb/ and nyu-gt/ here")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--frames", default=None,
                   help="comma-separated frame names to keep instead of ranking, e.g. the 24 this guide uses")
    args = p.parse_args()

    out = Path(args.out)
    (out / "nyu-rgb").mkdir(parents=True, exist_ok=True)
    (out / "nyu-gt").mkdir(parents=True, exist_ok=True)

    candidates, skipped = [], 0
    for path in sorted(Path(args.src).glob("*.h5")):
        try:
            with h5py.File(path, "r") as f:
                rgb = np.array(f["rgb"])          # (3, H, W) uint8
                depth = np.array(f["depth"])      # (H, W) float32, meters
        except OSError:
            # The split archive is fetched by byte range, so its last member is
            # usually truncated. One short file is expected, not a problem.
            skipped += 1
            continue
        candidates.append((spread(depth), path.stem, rgb.transpose(1, 2, 0), depth))
    if skipped:
        print(f"skipped {skipped} unreadable (truncated) file(s)")

    candidates.sort(key=lambda c: -c[0])
    if args.frames:
        wanted = args.frames.split(",")
        kept = [c for c in candidates if c[1] in wanted]
        missing = sorted(set(wanted) - {c[1] for c in kept})
        if missing:
            raise SystemExit(f"not in --src: {' '.join(missing)}")
    else:
        kept = candidates[: args.limit]

    print(f"{len(candidates)} frames available, keeping the {len(kept)} widest\n")
    print(f"{'frame':8s} {'spread':>8s} {'min':>7s} {'max':>7s}")
    for sp, name, rgb, depth in kept:
        Image.fromarray(rgb).save(out / "nyu-rgb" / f"{name}.png")
        np.save(out / "nyu-gt" / f"{name}.npy", depth.astype(np.float32))
        print(f"{name:8s} {sp:7.2f}m {depth.min():6.2f}m {depth.max():6.2f}m")

    spreads = np.array([c[0] for c in kept])
    print(f"\nmean spread {spreads.mean():.2f} m")
    print(f"wrote {len(kept)} pairs to {out}/")


if __name__ == "__main__":
    main()
