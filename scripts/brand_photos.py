"""Photos for the brand kit's covers (render.py with media/brand.json): f(w, h) returns a
Pillow image exactly w x h.

thumb: one market frame, the camera above Depth Anything V2-S w8a8's nearness map of the
same frame (the board's NPU output, results/nearness), split by a thin ink line.
"""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brand_tokens as T  # noqa: E402
import render_media as R  # noqa: E402

CLIP, FRAME, STEM = R.THUMB


def thumb(w: int, h: int) -> Image.Image:
    cam = R.read_clip(R.ROOT / "test-data" / f"{CLIP}.mp4", FRAME + 1)[FRAME]
    aspect = cam.shape[1] / cam.shape[0]
    gap = max(4, round(h * 0.008))
    top = (h - gap) // 2
    out = np.zeros((h, w, 3), np.uint8)
    out[:] = T.INK
    out[:top] = R.cover(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB), w, top)
    out[top + gap:] = R.cover(R.heat(R.load_near(CLIP, STEM)[FRAME]), w, h - top - gap, aspect)
    return Image.fromarray(out)
