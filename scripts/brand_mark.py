"""The author's small corner mark on published images, when a brand kit is available.

Set BRAND_DIR to a folder holding the brand kit (tokens.py and logo/), or pass --brand to
render_media.py or render_video.py. Without it every renderer writes plain images, so the
guide reproduces without the kit.

The mark goes bottom-right by default, in the corner clear of anything a reader reads;
pass corner="bl", "tr" or "tl" where that corner holds text. Anything the video reuses
(the README clips, the chart) is also kept unmarked in masters/, so no video frame ever
carries two marks.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MASTERS = ROOT / "masters"
_kit = None


def use(brand_dir: str | None) -> None:
    """Point at a brand kit folder (from a --brand flag)."""
    if brand_dir:
        os.environ["BRAND_DIR"] = str(brand_dir)
        global _kit
        _kit = None


def kit():
    global _kit
    if _kit is None and os.environ.get("BRAND_DIR"):
        import sys
        if os.environ["BRAND_DIR"] not in sys.path:     # tokens.ground() imports grounds.py beside it
            sys.path.insert(0, os.environ["BRAND_DIR"])
        spec = importlib.util.spec_from_file_location("brand_kit", Path(os.environ["BRAND_DIR"]) / "tokens.py")
        _kit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_kit)
    return _kit


def _place(W: int, H: int, corner: str):
    """paste_bug's geometry (3.5% of the height, margin 3% of the height) in any corner:
    (center x, top, square size, mark height)."""
    mark_h = 0.035 * H
    size = round(mark_h / 0.8935)            # the PNG's square holds the mark at 89.35%
    mark_w = mark_h * 104 / 117.779
    cx = 0.03 * H + mark_w / 2 if corner[1] == "l" else W - 0.03 * H - mark_w / 2
    top = (0.03 * H - (size - mark_h) / 2 if corner[0] == "t"
           else H - 0.03 * H - mark_h - (size - mark_h) / 2)
    return cx, top, size, mark_h


_masks: dict = {}


def _mask(W: int, H: int, corner: str):
    """The mark's coverage (0..1) at its place in a W x H frame, and its bounding box."""
    key = (W, H, corner)
    if key not in _masks:
        canvas = Image.new("RGB", (W, H), (0, 0, 0))
        cx, top, size, _ = _place(W, H, corner)
        kit().paste_logo(canvas, cx, top, size, alpha=1.0)
        m = np.asarray(canvas.convert("L"), np.float32) / 255.0
        ys, xs = np.nonzero(m > 0.02)
        _masks[key] = (m, (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
    return _masks[key]


def background(rgb: np.ndarray, corner: str = "br") -> float:
    """Mean luminance (0..255) of what the mark would sit on."""
    m, (y0, y1, x0, x1) = _mask(rgb.shape[1], rgb.shape[0], corner)
    return float(rgb[y0:y1, x0:x1].mean())


def shade_for(lum: float) -> float:
    """White on dark, black on light: the brand's mark at 35% either way."""
    return 255.0 if lum < 140 else 0.0


def mark(img, corner: str = "br", shade: float | None = None):
    """Return the image (Pillow, or an RGB/BGR numpy array) with the corner mark: white
    over a dark corner, black over a light one (or the given shade, 0..255). A numpy
    array keeps its channel order."""
    if kit() is None:
        return img
    arr = isinstance(img, np.ndarray)
    rgb = np.asarray(img if arr else img.convert("RGB")).astype(np.float32)
    m, _ = _mask(rgb.shape[1], rgb.shape[0], corner)
    if shade is None:
        shade = shade_for(background(rgb, corner))
    a = 0.35 * m[..., None]
    out = (rgb * (1 - a) + shade * a).round().clip(0, 255).astype(np.uint8)
    return out if arr else Image.fromarray(out)


class Shader:
    """For video: the mark's shade follows the corner's brightness, switching between white
    and black with hysteresis and a short ease, so it never flickers."""

    def __init__(self, corner: str = "br", frames: int = 12):
        self.corner, self.frames, self.shade, self.target = corner, frames, None, None

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if kit() is None:
            return rgb
        lum = background(rgb.astype(np.float32), self.corner)
        if self.target is None:
            self.target = shade_for(lum)
            self.shade = self.target
        elif self.target == 255.0 and lum > 160:
            self.target = 0.0
        elif self.target == 0.0 and lum < 120:
            self.target = 255.0
        self.shade += (self.target - self.shade) / max(1, self.frames / 3)
        return mark(rgb, self.corner, self.shade)


SEED = 5      # this project's ground seed (brand: one per project, the same for all its images)


def ground(size, name: str = "low") -> Image.Image:
    """The brand ground for a card, chart or sheet (the kit's grounds.py); without the kit,
    flat petrol, so the guide still renders."""
    if kit() is None:
        from brand_tokens import PETROL
        return Image.new("RGB", tuple(size), PETROL)
    return kit().ground(tuple(size), name, seed=SEED)


def mark_on_ground(img: Image.Image, x: float, y2: float, side: str = "r", frac: float | None = None) -> Image.Image:
    """The mark on a brand ground: solid bone at 85 %, its outer edge on x, its bottom on y2
    (the layout's margins). On footage use mark()."""
    if kit() is not None:
        kit().paste_mark(img, x, y2, side, **({"frac": frac} if frac else {}))
    return img


def save(img: Image.Image, path: Path, corner: str = "br", master: bool = False, **kw) -> None:
    """Save the marked image at path; with master=True also keep it unmarked in masters/."""
    path = Path(path)
    if master:
        MASTERS.mkdir(exist_ok=True)
        img.save(MASTERS / path.name, **kw)
    mark(img, corner).save(path, **kw)
