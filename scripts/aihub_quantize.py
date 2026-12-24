#!/usr/bin/env python3
"""Quantize a Depth Anything model from the AI Hub zoo and profile it.

The zoo will export these models for you, but only at the precisions it lists:
`depth_anything_v2` offers float and w8a16, `depth_anything_v3` offers float
alone. Neither offers w8a8, which is the precision that makes either of them
real time on this board. So the quantization is done here through the raw API
with our own calibration frames.

Weights are 32-bit floats; shrinking them to 8-bit integers lets the NPU use its
fastest paths and cuts the VTCM spilling that shows up in the float profile.
AI Hub needs a sample of real frames to learn the right numeric ranges.

    ./venv/bin/python scripts/aihub_quantize.py --model depth_anything_v2 \\
        --height 392 --width 518 --calib test-data/nyu-rgb

Runs four cloud jobs in sequence: compile-to-ONNX, quantize, compile-to-TFLite,
profile. Expect several minutes.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np
import qai_hub as hub
import torch
from PIL import Image
from qai_hub_models.models.common import Precision
from qai_hub_models.utils.input_spec import make_torch_inputs

# The zoo's class name does not follow from its module name, so map explicitly
# rather than guessing at import time.
ZOO_MODELS = {
    "depth_anything_v2": "DepthAnythingV2",
    "depth_anything_v3": "DepthAnythingV3",
}


def load_zoo_model(model_id: str):
    if model_id not in ZOO_MODELS:
        raise SystemExit(f"unknown model {model_id}; expected one of "
                         f"{', '.join(ZOO_MODELS)}")
    module = importlib.import_module(f"qai_hub_models.models.{model_id}.model")
    return getattr(module, ZOO_MODELS[model_id]).from_pretrained()


def load_calibration(folder: Path, limit: int, size: tuple[int, int]) -> list[torch.Tensor]:
    """Each sample is its own (1, 3, H, W) tensor in [0,1] RGB.

    Normalization is applied inside the model's forward, so it must NOT be
    applied here — feeding pre-normalized data would calibrate the ranges
    against the wrong distribution.
    """
    width, height = size
    tensors = []
    images = [p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    for path in sorted(images)[:limit]:
        img = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0))
    if not tensors:
        raise SystemExit(f"no calibration images in {folder}")
    return tensors


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="depth_anything_v2", choices=sorted(ZOO_MODELS))
    p.add_argument("--device", default="Dragonwing IQ-9075 EVK")
    p.add_argument("--calib", default="test-data/nyu-rgb")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--output-dir", default="models")
    p.add_argument("--height", type=int, default=518,
                   help="must be a multiple of 14 (ViT patch size)")
    p.add_argument("--width", type=int, default=518)
    p.add_argument("--precision", default="w8a8", choices=["float", "w8a8", "w8a16"],
                   help="w8a16 keeps 16-bit activations: slower, far more faithful")
    p.add_argument("--name", default=None, help="output filename stem")
    args = p.parse_args()

    for name, v in (("height", args.height), ("width", args.width)):
        if v % 14:
            raise SystemExit(f"{name}={v} is not a multiple of 14 (ViT patch size)")

    device = hub.Device(args.device)
    model = load_zoo_model(args.model)
    input_spec = model.get_input_spec(height=args.height, width=args.width)
    print(f"input spec: {input_spec}")

    # quantize_job needs an ONNX target, not a raw torchscript trace.
    print("\n[1/4] compile -> ONNX")
    traced = torch.jit.trace(model.to("cpu"), make_torch_inputs(input_spec),
                             check_trace=False)
    onnx_job = hub.submit_compile_job(
        model=traced, input_specs=input_spec, device=device,
        options=f"--target_runtime onnx --output_names {','.join(model.get_output_names())}",
    )
    onnx_job.wait()
    print(f"  {onnx_job.job_id}: {onnx_job.get_status().state}")

    if args.precision == "float":
        print("\n[2/4] quantize -> skipped (float)")
        source = onnx_job.get_target_model()
    else:
        precision = getattr(Precision, args.precision)
        calibration = load_calibration(Path(args.calib), args.limit,
                                       (args.width, args.height))
        print(f"\n[2/4] quantize -> {args.precision}, "
              f"{len(calibration)} samples of {tuple(calibration[0].shape)}")
        quantize_job = hub.submit_quantize_job(
            model=onnx_job.get_target_model(),
            calibration_data={"image": calibration},
            activations_dtype=precision.activations_type,
            weights_dtype=precision.weights_type,
            options=model.get_hub_quantize_options(precision),
        )
        quantize_job.wait()
        print(f"  {quantize_job.job_id}: {quantize_job.get_status().state}")
        source = quantize_job.get_target_model()

    print("\n[3/4] compile -> TFLite")
    compile_job = hub.submit_compile_job(
        model=source, device=device, options="--target_runtime tflite",
    )
    compile_job.wait()
    print(f"  {compile_job.job_id}: {compile_job.get_status().state}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = compile_job.get_target_model()
    # The runner reads the model's depth orientation off its filename, so the
    # stem has to carry a family tag it recognizes (dav2 / da3).
    stem = args.name or (f"{'da3' if args.model.endswith('v3') else 'dav2s'}_"
                         f"{args.width}x{args.height}_{args.precision}")
    path = target.download(str(out / f"{stem}.tflite"))
    print(f"  downloaded {path} ({Path(path).stat().st_size / 1e6:.1f} MB)")

    print("\n[4/4] profile")
    profile_job = hub.submit_profile_job(model=target, device=device)
    profile_job.wait()
    profile = profile_job.download_profile()
    ex = profile["execution_summary"]

    latency_ms = ex["estimated_inference_time"] / 1000
    print(f"\n  device    : {args.device}")
    print(f"  inference : {latency_ms:.2f} ms  ({1000 / latency_ms:.1f} FPS)")
    print(f"  peak mem  : {ex['estimated_inference_peak_memory'] / 1e6:.1f} MB")

    units: dict[str, int] = {}
    for layer in profile.get("execution_detail", []):
        u = layer.get("compute_unit", "?")
        units[u] = units.get(u, 0) + 1
    total = sum(units.values()) or 1
    print("  layers    : " + ", ".join(
        f"{n} {u} ({n / total * 100:.0f}%)" for u, n in sorted(units.items(), key=lambda kv: -kv[1])))
    print(f"\n  {profile_job.url}")


if __name__ == "__main__":
    main()
