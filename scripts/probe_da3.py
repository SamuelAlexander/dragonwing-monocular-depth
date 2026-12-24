#!/usr/bin/env python3
"""Work out what Depth Anything V3's output actually means.

A depth model can emit meters (bigger = farther), relative depth (bigger =
farther, arbitrary scale), or relative inverse depth (bigger = NEARER). Getting
this wrong builds the scene inside out and every downstream metric silently
reports nonsense, so it is settled here against real ground truth rather than
assumed from the family name. V2 emits inverse depth; V3 is a different
architecture from a different lab and inherits no guarantee.

The test is a sign test: correlate the raw output against ground-truth meters
and against inverse meters. Whichever is strongly positive is the answer.

    ./venv/bin/python scripts/probe_da3.py
"""

import numpy as np
import torch
from PIL import Image
from pathlib import Path

from qai_hub_models.models.depth_anything_v3.model import DepthAnythingV3

CROP = (slice(45, 471), slice(41, 601))
GT_MIN, GT_MAX = 0.5, 10.0


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a.ravel())).astype(np.float64)
    rb = np.argsort(np.argsort(b.ravel())).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def main() -> None:
    model = DepthAnythingV3.from_pretrained().eval()

    rgb_dir, gt_dir = Path("test-data/nyu-rgb"), Path("test-data/nyu-gt")
    frames = sorted(rgb_dir.glob("*.png"))[:5]

    vs_depth, vs_inverse = [], []
    for path in frames:
        img = Image.open(path).convert("RGB").resize((518, 518), Image.BILINEAR)
        x = torch.from_numpy(
            np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            raw = model(x).squeeze().numpy()

        gt = np.load(gt_dir / f"{path.stem}.npy")
        pred = np.asarray(Image.fromarray(raw).resize((640, 480), Image.BILINEAR))
        gt, pred = gt[CROP], pred[CROP]
        valid = (gt > GT_MIN) & (gt < GT_MAX)

        s_depth = spearman(pred[valid], gt[valid])
        s_inverse = spearman(pred[valid], 1.0 / gt[valid])
        vs_depth.append(s_depth)
        vs_inverse.append(s_inverse)
        print(f"  {path.stem}: raw {raw.min():7.3f}..{raw.max():7.3f}   "
              f"spearman vs meters {s_depth:+.3f}   vs 1/meters {s_inverse:+.3f}")

    d, i = float(np.mean(vs_depth)), float(np.mean(vs_inverse))
    print(f"\nmean spearman vs meters {d:+.3f}, vs inverse meters {i:+.3f}")
    if i > d:
        print("=> output is INVERSE depth (bigger = nearer), same convention as V2")
    else:
        print("=> output is DEPTH (bigger = farther), opposite convention to V2")


if __name__ == "__main__":
    main()
