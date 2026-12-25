#!/usr/bin/env python3
"""The guide's pictures and clips, composed from what the board's NPU produced.

Nothing here runs a model. The inputs are recordings of NPU output:

  results/nearness/<clip>/<model>.npz   per-frame nearness maps, from dump_nearness.py
  results/pred/<set>/<frame>.npy        raw outputs on the NYU frames, from predict_frames.py
  results/bench_log.csv                 the latency every label quotes, from bench.py

so the layout can be redrawn on any computer and the pixels stay the board's.

    ./venv/bin/python scripts/render_media.py hero        # images/hero.mp4 + hero.gif, 4:3
    ./venv/bin/python scripts/render_media.py explainer   # images/pipeline.mp4 + .gif + .png, 4:3
    ./venv/bin/python scripts/render_media.py failures    # images/failures.png
    ./venv/bin/python scripts/render_media.py chart       # images/speed-vs-accuracy.png
    ./venv/bin/python scripts/render_media.py modes       # images/demo-modes.mp4, the live demo's four modes
    ./venv/bin/python scripts/render_media.py scenes      # images/scene-*.jpg, camera and five models
    ./venv/bin/python scripts/render_media.py diagram     # images/src/assets/: the diagram's two photos
    ./venv/bin/python scripts/render_media.py all

Covers and the Hackster tables are the brand kit's (media/brand.json); the how-it-works
diagram (README and Hackster) is images/src/how-it-works*.html:

    $BRAND_DIR/tools/render.py media/brand.json
    ./scripts/render_diagram.sh
    python3 $BRAND_DIR/tools/article_pngs.py README.md
    ./venv/bin/python scripts/render_media.py stamp --brand <dir>   # corner mark on the clips

With --brand <dir> or BRAND_DIR (the author's brand kit folder, not in this repository), every
image, clip and GIF gets the small corner mark (scripts/brand_mark.py) and the sheets get
the kit's ground; what the video reuses is kept unmarked in masters/, so a video frame
never carries two marks. Without the kit they render on flat petrol, unmarked.

Needs numpy, OpenCV, Pillow and ffmpeg (with libx264).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import brand_mark as B
import brand_tokens as T

ROOT = Path(__file__).resolve().parent.parent


def _ffmpeg() -> str:
    """$FFMPEG, else the arm64 build pip's imageio-ffmpeg ships, else ffmpeg on PATH."""
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


FFMPEG = _ffmpeg()
NEAR = ROOT / "results" / "nearness"
IMAGES = ROOT / "images"

NAMES = {"dav2s": "Depth Anything V2-S", "da3": "Depth Anything V3-S",
         "yolo26n-depth": "YOLO26n-depth", "yolo26m-depth": "YOLO26m-depth"}

# The four the hero shows: camera, then the three a reader would actually deploy.
HERO_MODELS = ["dav2s_518x392_w8a8", "yolo26m-depth_576x768_w8a8", "yolo26n-depth_576x768_w8a8"]
SCENES = [("market-crowd", "a market street"), ("night-market", "a night market"),
          ("road-traffic-lights", "a road, outdoors")]


# --------------------------------------------------------------------- data
def bench() -> dict[str, dict]:
    """Latest NPU row per model (performance mode at the default), keyed by model stem."""
    log = ROOT / "results" / "bench_log.csv"
    rows = {}
    with open(log) as f:
        for r in csv.DictReader(f):
            if r["backend"] != "htp" or r.get("htp_performance_mode", "default") != "default":
                continue
            rows[Path(r["model"]).stem] = r
    return rows


def invoke_ms(stem: str) -> float:
    r = bench()[stem]
    return float(r.get("invoke_mean_ms") or r["invoke_median_ms"])


def pretty(stem: str) -> tuple[str, str]:
    """dav2s_518x392_w8a8 -> ("Depth Anything V2-S", "w8a8")."""
    parts = stem.split("_")
    return NAMES.get(parts[0], parts[0]), parts[-1]


def load_near(clip: str, stem: str) -> np.ndarray:
    return np.load(NEAR / clip / f"{stem}.npz")["near"]


def read_clip(path: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def clip_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


# ----------------------------------------------------------------- drawing
_fonts: dict = {}


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    if (weight, size) not in _fonts:
        _fonts[(weight, size)] = ImageFont.truetype(T.FONT[weight], size)
    return _fonts[(weight, size)]


def heat(near_u8: np.ndarray) -> np.ndarray:
    """Nearness (uint8, 255 = nearest) -> RGB inferno, the colormap the demo uses."""
    return cv2.cvtColor(cv2.applyColorMap(near_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def cover(img: np.ndarray, w: int, h: int, src_aspect: float | None = None) -> np.ndarray:
    """Fill w x h from the center of img, cropping the excess.

    src_aspect is the shape the picture really has. Model outputs come back at
    the model's input shape (518x392, 768x576), not the camera's, so they are
    first stretched back to the camera's aspect, then cropped like the camera.
    """
    if src_aspect is not None:
        ih = img.shape[0]
        img = cv2.resize(img, (int(round(ih * src_aspect)), ih), interpolation=cv2.INTER_LINEAR)
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    rw, rh = int(round(iw * s)), int(round(ih * s))
    r = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x0, y0 = (rw - w) // 2, (rh - h) // 2
    return r[y0:y0 + h, x0:x0 + w]


def header(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title: str,
           right: str = "", num: int | None = None, sub: str = "",
           right_col: tuple = T.ACCENT) -> None:
    """A tile's label bar on petrol: an optional step number in copper, the title in bone,
    a sub line in secondary text, and a right-hand value (copper by default: the key number)."""
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=T.PANEL)
    tx = x + 16
    if num is not None:
        d.text((x + 22, y + h / 2 + 1), str(num), font=font("ExtraBold", 44), fill=T.ACCENT, anchor="lm")
        tx = x + 22 + font("ExtraBold", 44).getlength(str(num)) + 20
        d.rectangle([tx - 10, y + 16, tx - 9, y + h - 17], fill=T.LINE)    # a hairline between number and words
        tx += 6
    if sub:
        d.text((tx, y + h * 0.36), title, font=font("Bold", 27), fill=T.TEXT, anchor="lm")
        d.text((tx, y + h * 0.75), sub, font=font("SemiBold", 20), fill=T.TEXT_2, anchor="lm")
    else:
        d.text((tx, y + h / 2), title, font=font("Bold", 25), fill=T.TEXT, anchor="lm")
    if right:
        d.text((x + w - 16, y + h / 2), right, font=font("Bold", 25), fill=right_col, anchor="rm")


class Encoder:
    """RGB frames in, H.264 MP4 out, with a silent stereo track so every platform takes it."""

    def __init__(self, path: Path, w: int, h: int, fps: float, audio: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-map", "0:v", "-map", "1:a", "-shortest", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-threads", "4", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.n = 0

    def write(self, rgb: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.n += 1

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


GIFS = {"hero": dict(width=720, fps=8, colors=96),        # under 10 MB
        "pipeline": dict(width=960, fps=12, colors=256),
        "demo-modes": dict(width=720, fps=8, colors=96)}
# Images made outside this script that need the mark added: none now. The covers
# (thumbnail, social preview, Hackster cover) come from the brand kit's render.py with
# media/brand.json, the diagram from scripts/render_diagram.sh, the Hackster tables from its
# article_pngs.py; all of them place their own mark.
STAMPED: list[str] = []


def stamp(src: Path, dst: Path) -> None:
    """Copy a clip with the corner mark on every frame."""
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    fps = clip_fps(src)
    p = subprocess.Popen([FFMPEG, "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    enc = Encoder(dst, w, h, fps, audio=False)
    shader = B.Shader()     # white on dark corners, black on bright ones, eased
    while len(buf := p.stdout.read(w * h * 3)) == w * h * 3:
        enc.write(shader(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()))
    p.wait()
    enc.close()


def take_master(out: Path, master: Path) -> None:
    """Keep out as the unmarked master, unless out is our own stamp of the current master.
    A stamp gets its master's timestamp (same_time), so a newer out is a fresh render."""
    master.parent.mkdir(parents=True, exist_ok=True)
    if not master.exists() or out.stat().st_mtime > master.stat().st_mtime + 1:
        out.replace(master)


def same_time(out: Path, master: Path) -> None:
    st = master.stat()
    os.utime(out, (st.st_atime, st.st_mtime))


def finish_clip(name: str) -> None:
    """After a clip is written to images/: mark it (keeping the master) and make its GIF."""
    out = IMAGES / f"{name}.mp4"
    if B.kit() is not None:
        master = B.MASTERS / f"{name}.mp4"
        out.replace(master)
        stamp(master, out)
        same_time(out, master)
        print(f"marked {out} (master in {master})")
    gif(out, IMAGES / f"{name}.gif", **GIFS[name])
    print(f"wrote {IMAGES / f'{name}.gif'}")


def stamp_existing() -> None:
    """Mark what is already rendered, from unmarked masters, without re-rendering."""
    for name in GIFS:
        out, master = IMAGES / f"{name}.mp4", B.MASTERS / f"{name}.mp4"
        take_master(out, master)
        stamp(master, out)
        same_time(out, master)
        gif(out, IMAGES / f"{name}.gif", **GIFS[name])
        print(f"marked {out} and {name}.gif")
    for pattern in STAMPED:
        for out in sorted(ROOT.glob(pattern)):
            master = B.MASTERS / out.relative_to(ROOT)
            take_master(out, master)
            B.mark(Image.open(master).convert("RGB")).save(out)
            same_time(out, master)
            print(f"marked {out}")


def gif(mp4: Path, out: Path, width: int = 800, fps: int = 12, start: float = 0,
        length: float | None = None, colors: int = 128) -> None:
    """The media skill's two-pass palette GIF."""
    span = ["-ss", f"{start}"] + (["-t", f"{length}"] if length else [])
    pal = out.with_suffix(".palette.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run([FFMPEG, "-v", "error", "-threads", "4", "-y", *span, "-i", str(mp4),
                    "-vf", f"{vf},palettegen=max_colors={colors}:stats_mode=diff", str(pal)], check=True)
    subprocess.run([FFMPEG, "-v", "error", "-threads", "4", "-y", *span, "-i", str(mp4), "-i", str(pal),
                    "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    str(out)], check=True)
    pal.unlink()


# --------------------------------------------------------------------- hero
HW, HH, GAP, BAR = 1440, 1080, 6, 52


def hero_frame(cam: np.ndarray, maps: list[np.ndarray], scene: str,
               labels: list[tuple[str, str]]) -> np.ndarray:
    """2x2, 4:3: the camera and three models on the same frame."""
    img = Image.new("RGB", (HW, HH), T.BG)
    d = ImageDraw.Draw(img)
    tw, th = (HW - GAP) // 2, (HH - GAP) // 2
    aspect = cam.shape[1] / cam.shape[0]
    tiles = [cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)] + [heat(m) for m in maps]
    for i, tile in enumerate(tiles):
        x, y = (i % 2) * (tw + GAP), (i // 2) * (th + GAP)
        pic = cover(tile, tw, th - BAR, None if i == 0 else aspect)
        img.paste(Image.fromarray(pic), (x, y + BAR))
        title, right = labels[i]
        header(d, x, y, tw, BAR, title, right, right_col=T.TEXT_2 if i == 0 else T.ACCENT)
    return np.asarray(img)


def hero_labels(scene: str) -> list[tuple[str, str]]:
    out = [("Camera", scene)]
    for stem in HERO_MODELS:
        name, prec = pretty(stem)
        out.append((f"{name} {prec}", f"{invoke_ms(stem):.1f} ms"))
    return out


# The night clip opens on 100 frames of pure bokeh; its people arrive near the end.
HERO_START = {"night-market": 54}


def hero_sequence(seconds: float = 4.0, fps: int = 30):
    """Yield hero frames: each scene for `seconds`, played at its own speed."""
    for clip, scene in SCENES:
        src = ROOT / "test-data" / f"{clip}.mp4"
        maps = [load_near(clip, s) for s in HERO_MODELS]
        n = min(len(m) for m in maps)
        cams = read_clip(src, n)
        sfps = clip_fps(src)
        labels = hero_labels(scene)
        start = HERO_START.get(clip, 0)
        for k in range(int(seconds * fps)):
            i = min(start + int(k / fps * sfps), n - 1)
            yield hero_frame(cams[i], [m[i] for m in maps], scene, labels)


def render_hero(fps: int = 30) -> None:
    out = IMAGES / "hero.mp4"
    enc = Encoder(out, HW, HH, fps, audio=False)
    for f in hero_sequence(fps=fps):
        enc.write(f)
    enc.close()
    print(f"wrote {out} ({enc.n} frames)")
    finish_clip("hero")


# ---------------------------------------------------------------- explainer
EXPLAIN_FRAME = "00016"     # the shelf and corridor: near-to-far in one picture
EXPLAIN_SET = "dav2s_w8a8_npu"
EXPLAIN_STEM = "dav2s_518x392_w8a8"


def explainer_data():
    from score import CROP, GT_MAX, GT_MIN, SLICER_BAND, normalize
    rgb = cv2.imread(str(ROOT / "test-data" / "nyu-rgb" / f"{EXPLAIN_FRAME}.png"))[CROP]
    raw = np.load(ROOT / "results" / "pred" / EXPLAIN_SET / f"{EXPLAIN_FRAME}.npy")[CROP].astype(np.float64)
    gt = np.clip(np.load(ROOT / "test-data" / "nyu-gt" / f"{EXPLAIN_FRAME}.npy")[CROP].astype(np.float64),
                 GT_MIN, GT_MAX)
    return rgb, raw, normalize(raw), normalize(1.0 / gt), SLICER_BAND


def explainer_frame(plane: float, data) -> np.ndarray:
    rgb, raw, near, near_gt, band = data
    img = Image.new("RGB", (HW, HH), T.BG)
    d = ImageDraw.Draw(img)
    tw, th = (HW - GAP) // 2, (HH - GAP) // 2
    bar = 84
    ph = th - bar
    ms = invoke_ms(EXPLAIN_STEM)
    lo, hi = float(raw.min()), float(raw.max())

    # 1. camera
    cam = cover(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), tw, ph)
    # 2. raw output, grey, on its own scale
    grey = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    raw_img = cover(cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB), tw, ph)
    # 3. nearness in the demo's colormap
    near_img = cover(heat((near * 255).astype(np.uint8)), tw, ph)
    # 4. the slicer: dim map, lit band, ground truth outlined
    mask = np.abs(near - plane) < band / 2
    gmask = (np.abs(near_gt - plane) < band / 2).astype(np.uint8)
    h = heat((near * 255).astype(np.uint8))
    sl = (h * 0.22).astype(np.uint8)
    sl[mask] = h[mask]
    edge = cv2.morphologyEx(gmask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    sl[edge] = T.AZURE     # "blue = ground truth": the footage azure, never the accent
    slice_img = cover(sl, tw, ph)

    tiles = [
        (cam, 1, "Camera frame", "resized to the model's 518x392 input"),
        (raw_img, 2, "NPU output", f"DA V2-S w8a8, {ms:.1f} ms, values {lo:.2f} to {hi:.2f}"),
        (near_img, 3, "Stretch to nearness", "2nd to 98th percentile to 0-1, bright = near"),
        (slice_img, 4, "Cut a slice", f"nearness {plane:.2f} lit, blue = ground truth"),
    ]
    for i, (pic, num, title, sub) in enumerate(tiles):
        x, y = (i % 2) * (tw + GAP), (i // 2) * (th + GAP)
        img.paste(Image.fromarray(pic), (x, y + bar))
        header(d, x, y, tw, bar, title, num=num, sub=sub)

    # a marker on panel 3 where the slice sits, so 3 and 4 read as one step
    x3, y3 = 0, th + GAP + bar
    bx1, bx2, by = x3 + 24, x3 + tw - 24, y3 + ph - 30
    grad = heat(np.tile(np.linspace(0, 255, bx2 - bx1).astype(np.uint8), (12, 1)))
    d.rectangle([bx1 - 3, by - 3, bx2 + 2, by + 14], fill=T.BG)
    img.paste(Image.fromarray(grad), (bx1, by))
    mx = bx1 + plane * (bx2 - bx1)
    d.polygon([(mx - 9, by - 14), (mx + 9, by - 14), (mx, by - 2)], fill=T.TEXT)
    return np.asarray(img)


def render_explainer(fps: int = 30, seconds: float = 8.0) -> None:
    data = explainer_data()
    out = IMAGES / "pipeline.mp4"
    enc = Encoder(out, HW, HH, fps, audio=False)
    n = int(seconds * fps)
    for k in range(n):
        # sweep near to far and back, easing at the ends
        u = 0.5 - 0.5 * np.cos(2 * np.pi * k / n)
        enc.write(explainer_frame(0.88 - 0.76 * u, data))
    enc.close()
    print(f"wrote {out} ({enc.n} frames)")
    B.save(Image.fromarray(explainer_frame(0.5, data)), IMAGES / "pipeline.png")
    print(f"wrote {IMAGES / 'pipeline.png'}")
    finish_clip("pipeline")


def render_diagram_assets() -> None:
    """The how-it-works diagram's "Time per frame" photos (images/src/how-it-works*.html): the
    explainer's camera frame and its nearness map, unmarked (the diagram carries the mark).
    scripts/render_diagram.sh renders the diagrams themselves."""
    rgb, raw, near, _, _ = explainer_data()
    out = IMAGES / "src" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    cam = cover(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), 756, 504)
    near_img = cover(heat((near * 255).astype(np.uint8)), 756, 504)
    for name, pic in (("frame.jpg", cam), ("nearness.jpg", near_img)):
        Image.fromarray(pic).save(out / name, quality=92)
        print(f"wrote {out / name}")


# ----------------------------------------------------------------- failures
FAILURES = [
    # clip, frame, title, line under it, [(model stem or None for camera, verdict)]
    ("road-traffic-lights", 90, "Outdoors, quantized YOLO26-depth runs out of range",
     "Its 8-bit output tops out at 10.62 m, the value it returns for 99.2% of this street. In float it sees past 40 m",
     [(None, ""), ("yolo26m-depth_576x768_w8a8", "fails"), ("dav2s_518x392_w8a8", "holds")]),
    ("night-market", 140, "At night, quantized Depth Anything smears",
     "Drift from its own float version: 0.190 here against 0.054 in daylight. YOLO26m drifts 0.047",
     [(None, ""), ("dav2s_518x392_w8a8", "fails"), ("yolo26m-depth_576x768_w8a8", "holds")]),
    ("market-crowd", 30, "Near things go flat: the w8a8 ceiling",
     "Quantized Depth Anything V2 never outputs more than 4.802, so the nearest head is a flat color",
     [(None, ""), ("dav2s_518x392_float", "float"), ("dav2s_518x392_w8a8", "w8a8")]),
]


def render_failures() -> None:
    W, pad, cw, gap = 1440, 24, 0, 8
    cw = (W - 2 * pad - 2 * gap) // 3
    chh = int(cw * 9 / 16)
    row_h = 96 + BAR + chh + 28
    img = B.ground((W, row_h * len(FAILURES) + pad), "low")
    d = ImageDraw.Draw(img)
    for r, (clip, idx, title, line, cells) in enumerate(FAILURES):
        y0 = pad + r * row_h
        d.text((pad, y0 + 30), title, font=font("ExtraBold", 32), fill=T.TEXT, anchor="ls")
        d.text((pad, y0 + 68), line, font=font("SemiBold", 20), fill=T.TEXT_2, anchor="ls")
        cam = read_clip(ROOT / "test-data" / f"{clip}.mp4", idx + 1)[idx]
        aspect = cam.shape[1] / cam.shape[0]
        for c, (stem, verdict) in enumerate(cells):
            x, y = pad + c * (cw + gap), y0 + 96
            if stem is None:
                pic, label = cover(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB), cw, chh), "Camera"
            else:
                pic = cover(heat(load_near(clip, stem)[idx]), cw, chh, aspect)
                name, prec = pretty(stem)
                label = f"{name.replace('Depth Anything', 'DA')} {prec}"
            img.paste(Image.fromarray(pic), (x, y + BAR))
            col = {"fails": T.ALERT, "holds": T.OK}.get(verdict, T.TEXT_2)
            header(d, x, y, cw, BAR, label, verdict, right_col=col)
    out = IMAGES / "failures.png"
    B.save(img, out)
    print(f"wrote {out}")


# -------------------------------------------------------------------- chart
def slicer_iou() -> dict[str, float]:
    """Slicer IoU per prediction set, from the task table in results/accuracy.log."""
    out = {}
    for line in (ROOT / "results" / "accuracy.log").read_text().splitlines():
        m = re.match(r"^(\S+_npu)\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)%", line)
        if m:
            out[m.group(1)] = float(m.group(2)) / 100
    return out


CHART = [  # pred set, bench stem, label
    ("dav2s_float_npu", "dav2s_518x392_float", "DA V2-S float"),
    ("dav2s_w8a8_npu", "dav2s_518x392_w8a8", "DA V2-S w8a8"),
    ("da3_float_npu", "da3_518x518_float", "DA V3-S float"),
    ("da3_w8a8_npu", "da3_518x518_w8a8", "DA V3-S w8a8"),
    ("yolo26m_float_npu", "yolo26m-depth_576x768_float", "YOLO26m float"),
    ("yolo26m_w8a8_npu", "yolo26m-depth_576x768_w8a8", "YOLO26m w8a8"),
    ("yolo26n_float_npu", "yolo26n-depth_576x768_float", "YOLO26n float"),
    ("yolo26n_w8a8_npu", "yolo26n-depth_576x768_w8a8", "YOLO26n w8a8"),
]


def render_chart() -> None:
    """Invoke latency against slicer IoU: speed and accuracy live on different models.
    The brand's chart sheet (1600 x 900 on the low ground): a statement, a caption, the plot,
    the sources under a hairline. Quantized builds in copper (the series the guide is
    about), float in bone; a haze line joins each model's two builds."""
    W, H = 1600, 900
    img = B.ground((W, H), "low")
    d = ImageDraw.Draw(img)
    m, CAP = 84, 0.70
    y = 74 + CAP * 56
    d.text((m, y), "Speed and accuracy live on different models", font=font("ExtraBold", 56), fill=T.TEXT, anchor="ls")
    y += 60
    d.text((m, y), "IQ-9075 NPU: invoke time (log scale) against slicer IoU on 24 NYU Depth V2 frames",
           font=font("SemiBold", 30), fill=T.TEXT_2, anchor="ls")
    # the footnote row under a hairline, the mark on its baseline at the right margin
    d.rectangle([m, H - 126, W - m, H - 125], fill=T.LINE)
    fy = H - 126 + 46 + CAP * 26 / 2
    d.text((m, fy), "Invoke: results/bench_log.csv, NPU, default performance mode. IoU: results/accuracy.log",
           font=font("SemiBold", 26), fill=T.TEXT_2, anchor="ls")

    ts = 34
    d.text((m, y + 66), "slicer IoU, higher is better", font=font("SemiBold", ts), fill=T.TEXT_2, anchor="ls")
    x1 = m + font("SemiBold", ts).getlength("30%") + 18
    x2, y1, y2 = W - m, y + 104, H - 126 - 118
    lo, hi = np.log10(5), np.log10(200)
    ymax = 0.37

    def px(ms, iou):
        return (x1 + 16 + (np.log10(ms) - lo) / (hi - lo) * (x2 - x1 - 16), y2 - iou / ymax * (y2 - y1))

    for iou in (0.0, 0.1, 0.2, 0.3):
        _, yy = px(5, iou)
        d.rectangle([x1, round(yy), x2, round(yy)], fill=T.LINE)
        d.text((x1 - 18, yy + CAP * ts / 2), f"{iou * 100:.0f}%", font=font("SemiBold", ts), fill=T.TEXT_2, anchor="rs")
    for ms in (5, 10, 20, 50, 100, 200):
        xx, _ = px(ms, 0)
        d.text((xx, y2 + 22 + CAP * ts), f"{ms}", font=font("SemiBold", ts), fill=T.TEXT_2, anchor="ms")
    d.text((x2, y2 + 22 + CAP * ts + 44), "invoke time on the NPU in ms, lower is faster",
           font=font("SemiBold", ts), fill=T.TEXT_2, anchor="rs")

    iou = slicer_iou()
    pts = {key: px(invoke_ms(stem), iou[key]) for key, stem, _ in CHART}
    SS = 3                                      # the marks and links supersampled, then pasted
    big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    db = ImageDraw.Draw(big)
    for fam in ("dav2s", "da3", "yolo26m", "yolo26n"):
        a, b = pts[f"{fam}_float_npu"], pts[f"{fam}_w8a8_npu"]
        db.line([(a[0] * SS, a[1] * SS), (b[0] * SS, b[1] * SS)], fill=T.HAZE + (255,), width=3 * SS)
    for key, stem, label in CHART:
        x, yy = pts[key]
        r = 12 * SS
        x, yy = x * SS, yy * SS
        if "w8a8" in key:
            db.ellipse([x - r, yy - r, x + r, yy + r], fill=T.ACCENT + (255,))
        else:
            db.ellipse([x - r, yy - r, x + r, yy + r], fill=T.PETROL + (255,), outline=T.TEXT + (255,), width=4 * SS)
    small = big.resize((W, H), Image.LANCZOS)
    img.paste(small, (0, 0), small)
    d = ImageDraw.Draw(img)
    # where each label sits from its point: (dx, name baseline dy, anchor); the values line 30 px under the name
    place = {"dav2s_float_npu": (22, -4, "l"), "dav2s_w8a8_npu": (-22, -4, "r"),
             "yolo26m_w8a8_npu": (-22, -44, "r"), "yolo26m_float_npu": (8, -52, "l"),
             "yolo26n_w8a8_npu": (-14, 52, "l"), "yolo26n_float_npu": (22, -4, "l"),
             "da3_float_npu": (146, -50, "r"), "da3_w8a8_npu": (0, 54, "m")}
    for key, stem, label in CHART:
        x, yy = pts[key]
        dx, dy, side = place[key]
        anchor = side + "s"
        d.text((x + dx, yy + dy), label, font=font("Bold", 30), fill=T.ACCENT if "w8a8" in key else T.TEXT, anchor=anchor)
        d.text((x + dx, yy + dy + 30), f"{invoke_ms(stem):.1f} ms, {iou[key] * 100:.1f}%", font=font("SemiBold", 24),
               fill=T.TEXT_2, anchor=anchor)
    # the key, top right of the plot: each build in its own color
    f = font("SemiBold", ts)
    lx = x2 - f.getlength("float") - 34
    ly = y + 66 - CAP * ts / 2
    d.ellipse([lx, ly - 11, lx + 22, ly + 11], fill=T.PETROL, outline=T.TEXT, width=4)
    d.text((lx + 34, y + 66), "float", font=f, fill=T.TEXT, anchor="ls")
    lx2 = lx - 48 - f.getlength("w8a8 (quantized)") - 34
    d.ellipse([lx2, ly - 11, lx2 + 22, ly + 11], fill=T.ACCENT)
    d.text((lx2 + 34, y + 66), "w8a8 (quantized)", font=f, fill=T.ACCENT, anchor="ls")
    out = IMAGES / "speed-vs-accuracy.png"
    B.MASTERS.mkdir(exist_ok=True)
    img.save(B.MASTERS / out.name)               # unmarked: the video's chart card adds its own mark
    B.mark_on_ground(img, W - m, fy)             # on the footnote's baseline, right edge on the margin
    img.save(out)
    print(f"wrote {out}")


# -------------------------------------------------------------------- modes
MODES_CLIP, MODES_STEM = "room-desk", "dav2s_518x392_w8a8"


def modes_frame(frame: np.ndarray, near_u8: np.ndarray, t: float, modes: dict) -> np.ndarray:
    """The live demo's four modes, drawn by the demo's own renderers."""
    depth = cv2.resize(near_u8.astype(np.float32) / 255.0, (frame.shape[1], frame.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
    u = 0.5 - 0.5 * np.cos(2 * np.pi * t / 6.0)       # one sweep every 6 s
    modes["slicer"].plane.value = 0.85 - 0.7 * u
    modes["flood"].level.value = 0.15 + 0.6 * u
    modes["sonar"].levels(depth)
    img = Image.new("RGB", (HW, HH), T.BG)
    d = ImageDraw.Draw(img)
    tw, th = (HW - GAP) // 2, (HH - GAP) // 2
    blurbs = {"heatmap": ("Heatmap", "every pixel"), "slicer": ("Slicer", "a thin plane, swept near to far"),
              "flood": ("Flood", "everything farther than a rising level"),
              "sonar": ("Sonar", "left and right occupancy, played as audio")}
    for i, name in enumerate(("heatmap", "slicer", "flood", "sonar")):
        x, y = (i % 2) * (tw + GAP), (i // 2) * (th + GAP)
        out = cv2.cvtColor(modes[name].render(frame, depth), cv2.COLOR_BGR2RGB)
        img.paste(Image.fromarray(cover(out, tw, th - 84)), (x, y + 84))
        title, sub = blurbs[name]
        header(d, x, y, tw, 84, title, num=i + 1, sub=sub)
    return np.asarray(img)


def render_modes(fps: int = 30) -> None:
    from modes import MODES
    near = load_near(MODES_CLIP, MODES_STEM)
    src = ROOT / "test-data" / f"{MODES_CLIP}.mp4"
    cams = read_clip(src, len(near))
    sfps = clip_fps(src)
    modes = {cls.name: cls() for cls in MODES}
    out = IMAGES / "demo-modes.mp4"
    enc = Encoder(out, HW, HH, fps, audio=False)
    n = int(len(cams) / sfps * fps)
    for k in range(n):
        i = min(int(k / fps * sfps), len(cams) - 1)
        enc.write(modes_frame(cams[i], near[i], k / fps, modes))
    enc.close()
    print(f"wrote {out} ({enc.n} frames)")
    still = Image.fromarray(modes_frame(cams[len(cams) // 2], near[len(cams) // 2], 1.5,
                                {cls.name: cls() for cls in MODES}))
    B.save(still, IMAGES / "demo-modes.png")
    print(f"wrote {IMAGES / 'demo-modes.png'}")
    finish_clip("demo-modes")


# ------------------------------------------------------------------- scenes
SCENE_MODELS = ["dav2s_518x392_float", "dav2s_518x392_w8a8", "da3_518x518_float",
                "yolo26n-depth_576x768_w8a8", "yolo26m-depth_576x768_w8a8"]
SCENE_STILLS = [("market-crowd", 30, "scene-market"), ("road-traffic-lights", 90, "scene-traffic"),
                ("night-market", 140, "scene-night"), ("room-desk", 180, "scene-room")]


def render_scenes() -> None:
    """3x2 stills: the camera, then five model outputs on the same frame."""
    W, gap, bar = 1920, 6, 48
    tw = (W - 2 * gap) // 3
    ph = int(round(tw * 9 / 16))
    th = bar + ph
    for clip, idx, name in SCENE_STILLS:
        cam = read_clip(ROOT / "test-data" / f"{clip}.mp4", idx + 1)[idx]
        aspect = cam.shape[1] / cam.shape[0]
        img = Image.new("RGB", (W, 2 * th + gap), T.BG)
        d = ImageDraw.Draw(img)
        tiles = [("Camera", "", cover(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB), tw, ph))]
        for stem in SCENE_MODELS:
            nm, prec = pretty(stem)
            tiles.append((f"{nm} {prec}", f"{invoke_ms(stem):.1f} ms",
                          cover(heat(load_near(clip, stem)[idx]), tw, ph, aspect)))
        for i, (title, right, pic) in enumerate(tiles):
            x, y = (i % 3) * (tw + gap), (i // 3) * (th + gap)
            img.paste(Image.fromarray(pic), (x, y + bar))
            header(d, x, y, tw, bar, title, right, right_col=T.TEXT)
        out = IMAGES / f"{name}.jpg"
        B.save(img, out, quality=88)
        print(f"wrote {out}")


# -------------------------------------------------------------------- thumb
THUMB = ("market-crowd", 30, "dav2s_518x392_w8a8")


def render_thumb() -> None:
    """The photo for the covers as a file (masters/thumb-photo.png). render.py takes it
    from scripts/brand_photos.py:thumb instead, cropped to each cover's shape."""
    clip, idx, stem = THUMB
    cam = read_clip(ROOT / "test-data" / f"{clip}.mp4", idx + 1)[idx]
    aspect = cam.shape[1] / cam.shape[0]
    S, gap = 720, 6
    h = (S - gap) // 2
    out = np.zeros((S, S, 3), np.uint8)
    out[:] = T.BG
    out[:h] = cover(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB), S, h)
    out[S - h:] = cover(heat(load_near(clip, stem)[idx]), S, h, aspect)
    dst = B.MASTERS / "thumb-photo.png"   # unmarked: the thumbnail template adds its own mark
    dst.parent.mkdir(exist_ok=True)
    Image.fromarray(out).save(dst)
    print(f"wrote {dst}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["hero", "explainer", "failures", "chart", "modes", "scenes", "thumb", "all",
                                    "stamp", "diagram"])
    p.add_argument("--brand", default=None, help="brand kit folder (or set BRAND_DIR): mark every output")
    p.add_argument("--near-dir", default=None, help="read nearness dumps from here instead")
    p.add_argument("--still", type=float, default=None, help="hero: write one PNG at this time instead")
    a = p.parse_args()
    global NEAR
    B.use(a.brand)
    if a.what == "stamp":
        if B.kit() is None:
            raise SystemExit("stamp needs --brand")
        stamp_existing()
        return
    if a.near_dir:
        NEAR = Path(a.near_dir)
    if a.what == "hero" and a.still is not None:
        for k, f in enumerate(hero_sequence()):
            if k == int(a.still * 30):
                B.save(Image.fromarray(f), IMAGES / "hero.png")
                print(f"wrote {IMAGES / 'hero.png'}")
                return
    jobs = {"hero": render_hero, "explainer": render_explainer, "failures": render_failures,
            "chart": render_chart, "modes": render_modes, "scenes": render_scenes, "thumb": render_thumb,
            "diagram": render_diagram_assets}
    for name, fn in jobs.items():
        if a.what in (name, "all"):
            fn()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
