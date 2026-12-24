#!/usr/bin/env python3
"""Two facts about the models' raw output, settled on the board's own predictions.

1. Which way does each model's output run? A sign test against NYU ground
   truth: correlate the raw output (Spearman, inside the Eigen crop) with meters
   and with inverse meters. Whichever is strongly positive is the answer.
2. Does the quantized Depth Anything V2 have an output ceiling? Per frame, the
   float model's maximum against the w8a8 model's, and the share of pixels
   pinned at the w8a8 maximum.

Reads results/pred/<set>/*.npy (written on the board by predict_frames.py) and
test-data/nyu-gt. Runs anywhere.

    ./venv/bin/python scripts/output_checks.py | tee results/output_checks.log
"""

from pathlib import Path

import numpy as np

from score import CROP, GT_MAX, GT_MIN

ROOT = Path(__file__).resolve().parent.parent
PRED, GT = ROOT / "results" / "pred", ROOT / "test-data" / "nyu-gt"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a.ravel())).astype(np.float64)
    rb = np.argsort(np.argsort(b.ravel())).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def frames(name: str) -> list[str]:
    return sorted(p.stem for p in (PRED / name).glob("*.npy"))


def main() -> None:
    print("1. Which way the raw output runs (Spearman inside the Eigen crop, mean over frames)\n")
    print(f"{'prediction set':22s}{'vs meters':>12s}{'vs 1/meters':>14s}   reading")
    for name in ("dav2s_float_npu", "dav2s_w8a8_npu", "da3_float_npu", "da3_w8a8_npu",
                 "yolo26n_float_npu", "yolo26m_float_npu"):
        m, inv = [], []
        for stem in frames(name):
            p = np.load(PRED / name / f"{stem}.npy")[CROP].astype(np.float64)
            g = np.clip(np.load(GT / f"{stem}.npy")[CROP].astype(np.float64), GT_MIN, GT_MAX)
            m.append(spearman(p, g))
            inv.append(spearman(p, 1.0 / g))
        a, b = float(np.mean(m)), float(np.mean(inv))
        reading = "bigger = farther" if a > b else "bigger = nearer"
        print(f"{name:22s}{a:+12.3f}{b:+14.3f}   {reading}")

    print("\n2. Depth Anything V2-S output maximum per frame, float against w8a8 (NPU)\n")
    fmax, wmax = [], []
    stems = frames("dav2s_w8a8_npu")
    for stem in stems:
        fmax.append(float(np.load(PRED / "dav2s_float_npu" / f"{stem}.npy").max()))
        wmax.append(float(np.load(PRED / "dav2s_w8a8_npu" / f"{stem}.npy").max()))
    ceiling = max(wmax)
    pinned = [float((np.load(PRED / "dav2s_w8a8_npu" / f"{s}.npy") >= ceiling - 1e-3).mean() * 100)
              for s in stems]
    print(f"frames: {len(fmax)}")
    print(f"float maximum:  {min(fmax):.3f} to {max(fmax):.3f}, {len(set(round(x, 3) for x in fmax))} distinct values")
    print(f"w8a8 maximum:   {min(wmax):.3f} to {ceiling:.3f}; "
          f"{sum(w >= ceiling - 1e-3 for w in wmax)} of {len(wmax)} frames reach exactly {ceiling:.3f}")
    cpu = [float(np.load(PRED / "dav2s_w8a8_cpu" / f"{s}.npy").max()) for s in stems]
    print(f"same w8a8 file on the CPU: maximum {max(cpu):.3f}; "
          f"{sum(w >= ceiling - 1e-3 for w in cpu)} of {len(cpu)} frames reach it")
    worst = int(np.argmax(pinned))
    print(f"pixels at {ceiling:.3f}: up to {pinned[worst]:.2f}% of a frame (frame {stems[worst]}), "
          f"{sum(p > 5 for p in pinned)} frames above 5%")


if __name__ == "__main__":
    main()
