#!/usr/bin/env python3
"""Does the calibration set decide where a quantized model works?

The rendered night-market comparison showed Depth Anything V2-S w8a8 dissolving
into a smear while its own float version handled the scene. The model was
quantized on 24 well-lit indoor frames, so the suspicion was that a dark scene
pushes activations outside every range the quantizer ever saw.

This tests it directly. Two quantizations of the same model, differing only in
the calibration folder:

  NYU-only   24 well-lit indoor frames
  mixed      12 of those, plus 8 night-market and 4 daylight market-street frames
             (scripts/make_calib_mixed.py)

Both are scored the same way: how far the quantized output drifts from the float
model's output on the same frames. The float model is the thing quantization is
supposed to approximate, so drift from it is quantization damage and nothing
else.

    ./venv/bin/python scripts/calib_experiment.py
"""

import argparse

import cv2
import numpy as np

from depth_common import DepthModel


def sample(source: str, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(source)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / count))
        ok, frame = cap.read()
        if ok:
            out.append(frame)
    cap.release()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--float", dest="float_model",
                   default="models/dav2s_518x392_float.tflite")
    p.add_argument("--original", default="models/dav2s_518x392_w8a8.tflite")
    p.add_argument("--mixed", default="models/dav2s_518x392_w8a8_mixedcalib.tflite")
    p.add_argument("--backend", default="htp")
    p.add_argument("--count", type=int, default=6)
    args = p.parse_args()

    scenes = {
        "night-market": "test-data/night-market.mp4",
        "market-crowd": "test-data/market-crowd.mp4",
        "room-desk": "test-data/room-desk.mp4",
    }
    frames = {k: sample(v, args.count) for k, v in scenes.items()}

    outputs: dict[tuple[str, str], list[np.ndarray]] = {}
    for tag, path in (("float", args.float_model), ("nyu", args.original),
                      ("mixed", args.mixed)):
        model = DepthModel(path, backend=args.backend)
        for scene, fl in frames.items():
            outputs[(scene, tag)] = [
                model.to_nearness(model.invoke(model.preprocess(f))[0]) for f in fl]

    def drift(scene: str, tag: str) -> float:
        ref = outputs[(scene, "float")]
        return float(np.mean([np.abs(a - b).mean()
                              for a, b in zip(ref, outputs[(scene, tag)])]))

    print("Quantization damage: how far w8a8 drifts from the same model in float\n")
    print(f"{'scene':16s}{'brightness':>12s}{'NYU-only':>12s}{'mixed':>10s}{'change':>10s}")
    print("-" * 60)
    for scene, fl in frames.items():
        brightness = float(np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()
                                    for f in fl]))
        a, b = drift(scene, "nyu"), drift(scene, "mixed")
        print(f"{scene:16s}{brightness:9.0f}/255{a:12.4f}{b:10.4f}"
              f"{(a - b) / a * 100:9.1f}%")

    print("\n'change' is how much the mixed calibration reduced the damage.")


if __name__ == "__main__":
    main()
