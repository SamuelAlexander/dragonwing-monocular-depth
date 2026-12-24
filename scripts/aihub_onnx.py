#!/usr/bin/env python3
"""Compile any ONNX depth model to TFLite on Qualcomm AI Hub, float and quantized.

aihub_quantize.py goes through qai_hub_models' Depth Anything wrapper.
YOLO26-depth comes out of Ultralytics as plain ONNX, so the pipeline is shorter:
compile -> TFLite -> profile, and optionally quantize in between.

    ./venv/bin/python scripts/aihub_onnx.py \
        --onnx models/yolo26n-depth_576x768.onnx --precision float,w8a8 \
        --device "Dragonwing IQ-9075 EVK" --calib test-data/nyu-rgb --output-dir models
"""

import argparse
from pathlib import Path

import numpy as np
import qai_hub as hub
from PIL import Image

BASELINE_MS = 24.46  # Depth Anything V2 Small w8a8 518x392 on the IQ-9075 farm device, profile job jpeyk6775

# Weights stay INT8 in every quantized config; only activation width varies.
ACTIVATION_DTYPE = {"w8a8": hub.QuantizeDtype.INT8,
                    "w8a16": hub.QuantizeDtype.INT16}


def parse_size(stem: str) -> tuple[int, int]:
    """`..._768` -> (768, 768);  `..._576x768` -> (576, 768). Returns (h, w)."""
    tail = stem.rsplit("_", 1)[-1]
    if "x" in tail:
        h, w = tail.split("x")
        return int(h), int(w)
    return int(tail), int(tail)


def load_calibration(folder: Path, limit: int, size: tuple[int, int]) -> list[np.ndarray]:
    """[0,1] RGB NCHW, one tensor per sample — what Ultralytics feeds the graph.

    Ultralytics letterboxes rather than stretching, but calibration only needs a
    representative *distribution* of activation values, and a plain resize gives
    the same one without dragging in the letterbox helper.
    """
    height, width = size
    tensors = []
    images = [p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    for path in sorted(images)[:limit]:
        img = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensors.append(np.expand_dims(arr.transpose(2, 0, 1), 0))
    if not tensors:
        raise SystemExit(f"no calibration images in {folder}")
    return tensors


def report(job, label: str, size_mb: float | None) -> float:
    profile = job.download_profile()
    ex = profile["execution_summary"]
    ms = ex["estimated_inference_time"] / 1000

    units: dict[str, int] = {}
    for layer in profile.get("execution_detail", []):
        u = layer.get("compute_unit", "?")
        units[u] = units.get(u, 0) + 1
    total = sum(units.values()) or 1
    placement = ", ".join(f"{n} {u} ({n / total * 100:.0f}%)"
                          for u, n in sorted(units.items(), key=lambda kv: -kv[1]))

    print(f"\n  === {label} ===")
    if size_mb is not None:
        print(f"  size      : {size_mb:.1f} MB")
    print(f"  inference : {ms:.2f} ms  ({1000 / ms:.1f} FPS)")
    print(f"  peak mem  : {ex['estimated_inference_peak_memory'] / 1e6:.1f} MB")
    print(f"  layers    : {placement}")
    print(f"  vs DAv2 w8a8 392 ({BASELINE_MS} ms): {BASELINE_MS / ms:.2f}x")
    print(f"  {job.url}")
    return ms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--device", default="Dragonwing IQ-9075 EVK")
    p.add_argument("--precision", default="float,w8a8",
                   help="comma-separated: float, w8a8, w8a16")
    p.add_argument("--calib", default="test-data/nyu-rgb")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--output-dir", default="models")
    args = p.parse_args()

    onnx_path = Path(args.onnx)
    stem = onnx_path.stem
    size = parse_size(stem)
    device = hub.Device(args.device)
    wanted = [s.strip() for s in args.precision.split(",")]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{stem}  ({size[1]}x{size[0]} WxH)  on {args.device}")

    source = hub.upload_model(str(onnx_path))
    results = {}

    if "float" in wanted:
        print("\n[float] compile -> TFLite")
        job = hub.submit_compile_job(model=source, device=device,
                                     options="--target_runtime tflite")
        job.wait()
        print(f"  {job.job_id}: {job.get_status().state}")
        target = job.get_target_model()
        path = Path(target.download(str(out / f"{stem}_float.tflite")))
        results["float"] = report(
            hub.submit_profile_job(model=target, device=device),
            f"{stem} float", path.stat().st_size / 1e6)

    for precision in (p for p in wanted if p != "float"):
        activations = ACTIVATION_DTYPE[precision]
        calibration = load_calibration(Path(args.calib), args.limit, size)
        print(f"\n[{precision}] {len(calibration)} calibration samples "
              f"of {calibration[0].shape}")
        qjob = hub.submit_quantize_job(
            model=source,
            calibration_data={"images": calibration},
            activations_dtype=activations,
            weights_dtype=hub.QuantizeDtype.INT8,
        )
        qjob.wait()
        print(f"  quantize {qjob.job_id}: {qjob.get_status().state}")

        cjob = hub.submit_compile_job(model=qjob.get_target_model(), device=device,
                                      options="--target_runtime tflite")
        cjob.wait()
        status = cjob.get_status()
        print(f"  compile  {cjob.job_id}: {status.state}")
        if not status.success:
            raise SystemExit(f"compile failed: {status.message}")
        target = cjob.get_target_model()
        path = Path(target.download(str(out / f"{stem}_{precision}.tflite")))
        results[precision] = report(
            hub.submit_profile_job(model=target, device=device),
            f"{stem} {precision}", path.stat().st_size / 1e6)

    for precision, ms in results.items():
        if precision != "float" and "float" in results:
            print(f"\n{precision} speedup over float: "
                  f"{results['float'] / ms:.2f}x")


if __name__ == "__main__":
    main()
