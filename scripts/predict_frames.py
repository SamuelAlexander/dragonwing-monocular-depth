#!/usr/bin/env python3
"""Run a depth model over a folder of frames and save the raw maps.

Separating prediction from scoring keeps one copy of the metric code and lets
each model be predicted wherever it has to be. That matters more than it sounds:
a quantized graph does not compute the same thing on the CPU as it does on the
Hexagon NPU (see `quant_fidelity.py`), so a quantized model's predictions have
to come off the board to describe the board.

Output is resampled to the ground truth's 640x480 so every prediction set lands
on one grid. `INTER_LINEAR` is correct here because these are model outputs
being brought to a common resolution for comparison, not depth maps being
resized for reprojection, where averaging across a discontinuity would invent
surfaces that never existed.

    ./venv/bin/python scripts/predict_frames.py \\
        --model models/<model>.tflite --backend htp --name yolo26n_w8a8_npu
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from depth_common import DepthModel, claims_metric

GT_SIZE = (640, 480)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True, help="output subdirectory name")
    p.add_argument("--frames", default="test-data/nyu-rgb")
    p.add_argument("--out", default="results/pred")
    p.add_argument("--backend", default="htp", choices=["cpu", "htp", "gpu"])
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    model = DepthModel(args.model, backend=args.backend, threads=args.threads)
    out_dir = Path(args.out) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(Path(args.frames).glob("*.png"))
    if not paths:
        raise SystemExit(f"no .png frames in {args.frames}")

    print(f"{args.model}")
    print(f"  {model.width}x{model.height} {model.layout} on {args.backend}, "
          f"{model.orientation}")

    times = []
    for path in paths:
        bgr = cv2.imread(str(path))
        raw, ms = model.invoke(model.preprocess(bgr))
        times.append(ms)
        np.save(out_dir / f"{path.stem}.npy",
                cv2.resize(raw, GT_SIZE, interpolation=cv2.INTER_LINEAR))

    # Record what produced these maps. The scorer has to know whether the model
    # emits meters or inverse depth, and guessing that from a directory name is
    # how a whole results table ends up quietly inverted.
    (out_dir / "meta.json").write_text(json.dumps({
        "model": args.model,
        "backend": args.backend,
        "input": f"{model.width}x{model.height}",
        "layout": model.layout,
        "inverse": model.inverse,
        "metric": claims_metric(args.model),
        "frames": len(paths),
    }, indent=2) + "\n")

    # The first invoke carries graph preparation, so it is not a steady-state
    # number and does not belong in the median.
    steady = times[1:] if len(times) > 1 else times
    print(f"  {len(paths)} frames -> {out_dir}")
    print(f"  first invoke {times[0]:.1f} ms, median {np.median(steady):.1f} ms "
          f"(indicative only; bench.py is the timing authority)")


if __name__ == "__main__":
    main()
