#!/usr/bin/env python3
"""Record a clip from the board's USB webcam.

Two clips matter for this project and they want opposite things from the camera:

  * **static** — camera and scene both still, so every frame is nominally the
    same picture. Whatever the depth model's output does between frames is then
    the model's own noise and nothing else. This is what the temporal stability
    measurement needs.
  * **pan** — a slow sweep across the room, which is what the demo actually
    looks like in use.

MJPG is requested before the resolution: a UVC camera negotiates raw YUYV
otherwise and caps near 10 FPS at 720p.

    python3 scripts/record_clip.py --out test-data/room.mp4 --seconds 12
"""

import argparse
import time

import cv2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--warmup", type=float, default=2.0,
                   help="seconds discarded so auto-exposure settles before recording")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        raise SystemExit(f"cannot open /dev/video{args.device}")
    # Order matters: fourcc first, then size.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"capturing {w}x{h}")

    # Auto-exposure and auto-white-balance hunt for the first second or two, and
    # that hunting would land in the recording as brightness drift the depth
    # model then reacts to. Not what we are trying to measure.
    end = time.time() + args.warmup
    while time.time() < end:
        cap.read()

    # mp4v, not avc1: board OpenCV segfaults asking for H.264 (see GOTCHAS).
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))

    frames, start = 0, time.time()
    while time.time() - start < args.seconds:
        ok, frame = cap.read()
        if not ok:
            print("frame drop")
            continue
        writer.write(frame)
        frames += 1

    elapsed = time.time() - start
    cap.release()
    writer.release()
    print(f"{frames} frames in {elapsed:.1f} s  ({frames / elapsed:.1f} FPS)  -> {args.out}")


if __name__ == "__main__":
    main()
