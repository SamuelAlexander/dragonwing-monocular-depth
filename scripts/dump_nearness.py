#!/usr/bin/env python3
"""Run a clip through each model and save what it produced, for rendering later.

render_compare.py draws its pictures on the board as it goes. This script only
records: for every frame, the model's nearness map (the 0-1 map after the
percentile stretch, the same one the demo displays), stored as uint8 at the
model's own output resolution, plus the invoke time. Every video and figure in
the guide is then composed from these files on any computer, so the pictures are
the board's NPU output even when the layout is drawn elsewhere.

    ./venv/bin/python scripts/dump_nearness.py --source test-data/market-crowd.mp4 \\
        --models models/dav2s_518x392_w8a8.tflite models/yolo26n-depth_576x768_w8a8.tflite

Writes results/nearness/<clip>/<model>.npz with `near` (frames, h, w) uint8,
`ms` (frames,) float32 invoke times, and `backend`. With --raw it also keeps the
model's raw output as float16, which the pipeline explainer needs.
"""

import argparse
from pathlib import Path

import numpy as np

from depth_common import DepthModel
from render_compare import read_frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--backend", default="htp", choices=["cpu", "htp"])
    p.add_argument("--frames", type=int, default=150, help="0 = whole clip")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--raw", action="store_true", help="also keep raw outputs (float16)")
    p.add_argument("--out-dir", default="results/nearness")
    args = p.parse_args()

    frames = read_frames(args.source, args.frames, args.stride)
    out = Path(args.out_dir) / Path(args.source).stem
    out.mkdir(parents=True, exist_ok=True)
    print(f"{Path(args.source).name}: {len(frames)} frames on {args.backend}")

    for path in args.models:
        model = DepthModel(path, backend=args.backend)
        model.invoke(model.preprocess(frames[0]))      # graph preparation, untimed
        near, raw, ms = [], [], []
        for frame in frames:
            r, t = model.invoke(model.preprocess(frame))
            near.append((model.to_nearness(r) * 255 + 0.5).astype(np.uint8))
            if args.raw:
                raw.append(r.astype(np.float16))
            ms.append(t)
        extra = {"raw": np.stack(raw)} if args.raw else {}
        target = out / f"{Path(path).stem}.npz"
        np.savez_compressed(target, near=np.stack(near), ms=np.array(ms, np.float32),
                            backend=args.backend, **extra)
        print(f"  {Path(path).stem:36s} median invoke {np.median(ms):6.2f} ms -> {target}")


if __name__ == "__main__":
    main()
