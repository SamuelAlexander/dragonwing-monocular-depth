#!/usr/bin/env python3
"""Live monocular depth on the board, with four modes and switchable models.

The point of switching models live is that the difference is hard to argue about
in a table and obvious on a screen: put the slicer on a bookshelf, press `m`,
and watch one model resolve the individual shelves while another lights the
whole unit at once. The frame rate in the corner moves the other way.

Sources: a webcam, a video file, or a still image.

    ./venv/bin/python scripts/depth_demo.py --models models/*.tflite --display
    ./venv/bin/python scripts/depth_demo.py --models models/<m>.tflite \\
        --video test-data/room-desk.mp4 --out results/demo.mp4

Keys:
    q / Esc   quit                 m   next model
    Tab / n   next mode            s   sonar voice: clicks -> tone -> off
    up/down   main parameter       left/right  secondary parameter
    space     pause                h   hide the HUD
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from depth_common import DepthModel
from modes import MODES
from sonar_audio import SonarAudio

FONT = cv2.FONT_HERSHEY_SIMPLEX


class Fps:
    """Rolling median frame rate. Median, not mean, so one stall does not
    poison the readout for the next five seconds."""

    def __init__(self, window: int = 30):
        self.samples = deque(maxlen=window)

    def add(self, ms: float) -> None:
        self.samples.append(ms)

    @property
    def ms(self) -> float:
        return float(np.median(self.samples)) if self.samples else 0.0

    @property
    def fps(self) -> float:
        return 1000.0 / self.ms if self.ms > 0 else 0.0


def open_source(args) -> tuple[cv2.VideoCapture | None, np.ndarray | None]:
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"cannot read {args.image}")
        return None, img
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {args.video}")
        return cap, None

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open /dev/video{args.camera}")
    # MJPG before the resolution, or a UVC camera negotiates raw YUYV and caps
    # near 10 FPS at 720p.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, None


def draw_hud(img: np.ndarray, lines: list[str]) -> None:
    pad, line_h = 10, 22
    box_h = pad * 2 + line_h * len(lines)
    overlay = img[: box_h, : 430].copy()
    cv2.rectangle(overlay, (0, 0), (430, box_h), (0, 0, 0), -1)
    img[: box_h, : 430] = cv2.addWeighted(overlay, 0.45, img[: box_h, : 430], 0.55, 0)
    for i, text in enumerate(lines):
        y = pad + line_h * (i + 1) - 6
        cv2.putText(img, text, (pad, y), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--backend", default="htp", choices=["cpu", "htp"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", default=None)
    p.add_argument("--image", default=None)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--display", action="store_true", help="show a window")
    p.add_argument("--out", default=None, help="write an annotated .mp4")
    p.add_argument("--mode", default="heatmap",
                   choices=[m.name for m in MODES])
    p.add_argument("--voice", default="clicks", choices=["clicks", "tone", "off"])
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--max-frames", type=int, default=0, help="0 = until source ends")
    args = p.parse_args()

    for path in args.models:
        if not Path(path).exists():
            raise SystemExit(f"no such model: {path}")

    # Only the first model is loaded now. Each delegate costs seconds of graph
    # preparation, and loading four up front would stall the start by a minute
    # for models the viewer may never switch to.
    loaded: dict[str, DepthModel] = {}

    def get_model(path: str) -> DepthModel:
        if path not in loaded:
            print(f"preparing {Path(path).name} on {args.backend} "
                  f"(first load compiles the graph)...", flush=True)
            loaded[path] = DepthModel(path, backend=args.backend)
        return loaded[path]

    model_idx = 0
    model = get_model(args.models[model_idx])

    mode_idx = [m.name for m in MODES].index(args.mode)
    mode = MODES[mode_idx]()

    audio = None
    if not args.no_audio:
        audio = SonarAudio(voice=args.voice)
        audio.start()
        print(f"audio: {audio.status}")

    cap, still = open_source(args)
    writer = None
    infer_fps, loop_fps = Fps(), Fps()
    paused, show_hud, frames = False, True, 0

    if args.display:
        cv2.namedWindow("depth", cv2.WINDOW_NORMAL)

    try:
        while True:
            t_loop = time.perf_counter()
            if still is not None:
                frame = still.copy()
            elif not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                last_frame = frame
            else:
                frame = last_frame.copy()

            # The model's own invoke time, not the wrapper's. This number goes on
            # screen, so it has to mean the same thing as the latency table in
            # the README rather than quietly including preprocessing.
            raw, invoke_ms = model.invoke(model.preprocess(frame))
            infer_fps.add(invoke_ms)

            nearness = model.to_nearness(raw)
            # Modes index the depth map against frame pixels, so it has to be
            # the frame's size, not the model's.
            depth = cv2.resize(nearness, (frame.shape[1], frame.shape[0]),
                               interpolation=cv2.INTER_LINEAR)

            out = mode.render(frame, depth)

            if audio is not None:
                left, right = mode.levels(depth) if mode.uses_audio else (0.0, 0.0)
                audio.set_levels(left, right)

            loop_fps.add((time.perf_counter() - t_loop) * 1000)
            if show_hud:
                draw_hud(out, [
                    f"{Path(args.models[model_idx]).name}  [{args.backend}]",
                    f"mode {mode.name}   {mode.status()}",
                    f"invoke {infer_fps.ms:5.1f} ms ({infer_fps.fps:4.1f} FPS)   "
                    f"end-to-end {loop_fps.fps:4.1f} FPS",
                ])

            if args.out:
                if writer is None:
                    # mp4v, not avc1: board OpenCV segfaults asking for H.264.
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        args.out, cv2.VideoWriter_fourcc(*"mp4v"), 20.0,
                        (out.shape[1], out.shape[0]))
                writer.write(out)

            if args.display:
                cv2.imshow("depth", out)

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break

            key = cv2.waitKey(1) & 0xFF if args.display else 255
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                model_idx = (model_idx + 1) % len(args.models)
                model = get_model(args.models[model_idx])
                infer_fps.samples.clear()
            elif key in (ord("n"), 9):
                mode_idx = (mode_idx + 1) % len(MODES)
                mode = MODES[mode_idx]()
            elif key == ord("s") and audio is not None:
                print(f"sonar voice: {audio.cycle_voice()}")
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord(" "):
                paused = not paused
            elif key == 82:
                mode.adjust(+1, alt=False)
            elif key == 84:
                mode.adjust(-1, alt=False)
            elif key == 83:
                mode.adjust(+1, alt=True)
            elif key == 81:
                mode.adjust(-1, alt=True)
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if audio is not None:
            audio.close()
        if args.display:
            cv2.destroyAllWindows()

    print(f"{frames} frames   invoke {infer_fps.ms:.1f} ms "
          f"({infer_fps.fps:.1f} FPS)   end-to-end {loop_fps.fps:.1f} FPS")
    if args.out:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
