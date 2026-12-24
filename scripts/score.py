#!/usr/bin/env python3
"""Score every prediction set against NYU ground truth, two ways.

The two models disagree about what "depth" even means, so a single table would
be dishonest:

  * **YOLO26-depth** emits metric meters, larger = farther.
  * **Depth Anything V2** emits relative *inverse* depth, larger = nearer, on an
    arbitrary per-frame scale.

So this reports two things.

**Metric accuracy** — the standard NYU benchmark (delta1 / abs_rel / rmse), which
is what Ultralytics publishes. YOLO26 is scored directly because it claims
meters. Depth Anything cannot be: it has no scale. It gets an *oracle* per-frame
least-squares scale+shift fit in disparity space, the same alignment MiDaS and
the Depth Anything papers use. That number is an upper bound the device could
never reach, because fitting it needs the ground truth you are trying to predict.
It is here to show the ceiling, not to claim parity.

**App-space accuracy** — every mode consumes normalized *nearness* (0-1, 1.0 =
nearest) after the demo's percentile stretch (depth_common.py), so every model and the
ground truth are pushed through that same pipeline and compared there. No model's
output is clipped first, exactly as in the demo: 0.5 to 10 m means nothing to a model
without a scale, and clipping one to it flattens its nearest surfaces. These are
the numbers that decide whether the slicer lights up the right surfaces and
whether sonar buzzes the correct hand.

    ./venv/bin/python scripts/score.py
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Mode defaults, mirrored from depth_demo.py.
SLICER_PLANE, SLICER_BAND = 0.5, 0.12
FLOOD_LEVEL = 0.45
SONAR_NEAR, SONAR_ROI = 0.65, (0.20, 0.80)

# Standard NYU Eigen center crop, and Kinect's trustworthy range.
CROP = (slice(45, 471), slice(41, 601))
GT_MIN, GT_MAX = 0.5, 10.0


def normalize(x: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    """The demo's percentile stretch: map [p2, p98] to [0, 1] and clip."""
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def depth_to_disparity(depth: np.ndarray) -> np.ndarray:
    """Depth (bigger = farther) to disparity, as the demo's to_nearness() does it: no clip."""
    return 1.0 / np.maximum(depth, 1e-6)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a.ravel())).astype(np.float64)
    rb = np.argsort(np.argsort(b.ravel())).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def iou(m1: np.ndarray, m2: np.ndarray) -> float:
    union = np.logical_or(m1, m2).sum()
    return 1.0 if union == 0 else float(np.logical_and(m1, m2).sum() / union)


def sonar_occupancy(nearness: np.ndarray) -> tuple[float, float]:
    h, w = nearness.shape
    roi = nearness[int(h * SONAR_ROI[0]):int(h * SONAR_ROI[1])] > SONAR_NEAR
    return float(roi[:, : w // 2].mean()), float(roi[:, w // 2:].mean())


def align_disparity(pred_disp: np.ndarray, gt_depth: np.ndarray) -> np.ndarray:
    """Fit pred_disp*s + t to 1/gt, least squares, then invert back to meters.

    The scale-and-shift-invariant alignment from the MiDaS line of work. Uses the
    ground truth, so it is an oracle — a relative model has no way to do this at
    inference time.
    """
    target = 1.0 / gt_depth
    A = np.stack([pred_disp.ravel(), np.ones(pred_disp.size)], axis=1)
    s, t = np.linalg.lstsq(A, target.ravel(), rcond=None)[0]
    disp = s * pred_disp + t
    # Below this the fit has gone negative or absurd; clamp to the valid range.
    return 1.0 / np.clip(disp, 1.0 / GT_MAX, 1.0 / GT_MIN)


def metric_errors(pred_m: np.ndarray, gt_m: np.ndarray) -> dict[str, float]:
    ratio = np.maximum(pred_m / gt_m, gt_m / pred_m)
    return {
        "d1": float((ratio < 1.25).mean()),
        "abs_rel": float((np.abs(pred_m - gt_m) / gt_m).mean()),
        "rmse": float(np.sqrt(((pred_m - gt_m) ** 2).mean())),
    }


def score_set(pred_dir: Path, gt_dir: Path, kind: str) -> dict[str, float]:
    """kind is one of:

      'metric'   meters, bigger = farther. Scored directly AND aligned.
      'relative' arbitrary scale, bigger = farther. Aligned only: it makes no
                 metric claim, so scoring it against absolute meters would
                 report a delta1 near zero that measures nothing.
      'inverse'  arbitrary scale, bigger = nearer. Aligned only, same reason.
    """
    acc: dict[str, list[float]] = {}

    def add(key: str, value: float) -> None:
        acc.setdefault(key, []).append(value)

    for gt_path in sorted(gt_dir.glob("*.npy")):
        pred_path = pred_dir / gt_path.name
        if not pred_path.exists():
            continue
        gt = np.load(gt_path)[CROP].astype(np.float64)
        pred = np.load(pred_path)[CROP].astype(np.float64)
        gt = np.clip(gt, GT_MIN, GT_MAX)

        if kind == "inverse":
            # Already disparity-shaped: bigger = nearer, so it aligns directly.
            near_pred = normalize(pred)
            disparity = pred
        else:
            # Depth-shaped, bigger = farther. Invert to get disparity, which is
            # both what the alignment fits in and what nearness is built from.
            disparity = depth_to_disparity(pred)
            near_pred = normalize(disparity)
            if kind == "metric":
                # Only meters can be held to the Kinect's range in meters.
                for k, v in metric_errors(np.clip(pred, GT_MIN, GT_MAX), gt).items():
                    add(k, v)

        # Every model gets the aligned columns, so a metric model and a
        # scale-free one can be compared on equal terms, and so it is visible
        # how much of a published delta1 is the scale being fitted rather than
        # predicted.
        for k, v in metric_errors(align_disparity(disparity, gt), gt).items():
            add(f"{k}*", v)

        near_gt = normalize(1.0 / gt)
        add("spearman", spearman(near_pred, near_gt))
        add("mean_err", float(np.abs(near_pred - near_gt).mean()))
        add("slicer", iou(np.abs(near_pred - SLICER_PLANE) < SLICER_BAND / 2,
                          np.abs(near_gt - SLICER_PLANE) < SLICER_BAND / 2))
        add("flood", iou(near_pred < FLOOD_LEVEL, near_gt < FLOOD_LEVEL))
        (pl, pr), (gl, gr) = sonar_occupancy(near_pred), sonar_occupancy(near_gt)
        add("sonar", (abs(pl - gl) + abs(pr - gr)) / 2 * 100)
        # Does the loudest grip match? That is all the mode actually promises.
        add("sonar_side", float(np.sign(pl - pr) == np.sign(gl - gr)))

    return {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gt", default="test-data/nyu-gt")
    p.add_argument("--pred", default="results/pred")
    args = p.parse_args()

    gt_dir = Path(args.gt)
    sets = []
    for d in sorted(Path(args.pred).iterdir()):
        if not d.is_dir():
            continue
        # predict_frames.py records whether the model emits meters or inverse
        # depth. Fall back to the naming convention only for prediction sets
        # made before that existed.
        meta_path = d / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["inverse"]:
                kind = "inverse"
            else:
                kind = "metric" if meta.get("metric", True) else "relative"
        else:
            kind = "inverse" if d.name.startswith("dav2") else "metric"
        sets.append((d.name, kind))

    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(name, pool.submit(score_set, Path(args.pred) / name, gt_dir, kind))
                for name, kind in sets]
        rows = [(name, job.result()) for name, job in jobs]

    print("METRIC ACCURACY vs NYU ground truth")
    print("  as-predicted = straight out of the model, what the device gets")
    print("  aligned      = oracle per-frame scale+shift fitted to the ground "
          "truth; unreachable at runtime")
    hdr = (f"{'model':22s} {'delta1':>8s} {'abs_rel':>8s} {'rmse':>7s}   "
           f"{'delta1*':>8s} {'abs_rel*':>8s} {'rmse*':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for name, s in rows:
        raw = (f"{s['d1']:8.3f} {s['abs_rel']:8.3f} {s['rmse']:7.3f}"
               if "d1" in s else f"{'—':>8s} {'—':>8s} {'—':>7s}")
        print(f"{name:22s} {raw}   {s['d1*']:8.3f} {s['abs_rel*']:8.3f} "
              f"{s['rmse*']:7.3f}")

    print("\nAPP-SPACE ACCURACY  (normalized nearness, what the modes consume)")
    hdr = (f"{'model':22s} {'spearman':>9s} {'mean err':>9s} {'slicer':>8s} "
           f"{'flood':>7s} {'sonar':>8s} {'side ok':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for name, s in rows:
        print(f"{name:22s} {s['spearman']:9.4f} {s['mean_err']:9.4f} "
              f"{s['slicer']:7.1%} {s['flood']:6.1%} {s['sonar']:6.1f}pp "
              f"{s['sonar_side']:7.0%}")


if __name__ == "__main__":
    main()
