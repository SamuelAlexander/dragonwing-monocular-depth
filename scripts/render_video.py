#!/usr/bin/env python3
"""Render the guide's video from its own clips: no filming, no narration.

  0-12 s   the hero: camera and three models on a market, a night market, a road
 12-20 s   how it works: the four-stage pipeline explainer
 20-27 s   the live demo's four modes, on an office clip
 27-35 s   what each model costs on the NPU
 35-42 s   speed against accuracy
 42-49 s   how to choose
 49-54 s   title, repository, license

The 4:3 clips come from render_media.py (images/hero.mp4, pipeline.mp4,
demo-modes.mp4), which draws them from the board's recorded NPU output. Every
number on screen is read from results/, the same files the README quotes.

    ./venv/bin/python scripts/render_video.py --out media/monocular-depth.mp4
    ./venv/bin/python scripts/render_video.py --shape 4x3 --out media/monocular-depth-4x3.mp4
    ./venv/bin/python scripts/render_video.py --shape 4x5 --out media/monocular-depth-4x5.mp4
    ./venv/bin/python scripts/render_video.py --shape 9x16 --out media/monocular-depth-short.mp4
    (add --brand <dir with tokens.py and logo/> for the brand grounds and the corner mark;
     --safe-zone with --preview draws the content box)
    ./venv/bin/python scripts/render_video.py --preview 2 14 23 30 38 45 51 --out media/still.png

Needs numpy, OpenCV, Pillow and ffmpeg (with libx264). Silent, with a silent
audio track so every platform accepts it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brand_mark as B  # noqa: E402
import brand_tokens as T  # noqa: E402
import render_media as R  # noqa: E402

FPS = 30
REPO = "github.com/SamuelAlexander/dragonwing-monocular-depth"
FADE = 0.35


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def mix(c1, c2, f):
    return tuple(int(round(a + (b - a) * f)) for a, b in zip(c1, c2))


def wrap(text: str, fnt, width: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if fnt.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def clip_frames(path: Path, w: int, h: int, start: float = 0.0, length: float | None = None):
    span = ["-ss", f"{start}"] + (["-t", f"{length}"] if length else [])
    p = subprocess.Popen([R.FFMPEG, "-v", "error", *span, "-i", str(path), "-vf", f"fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


# ------------------------------------------------------------------ captions
# (clip, start, length, [(from s, title, line)])
CLIPS = [
    ("hero.mp4", 0.0, 12.0, [
        (0.0, "Three depth models on the same NPU",
         "A market street on the Dragonwing IQ-9075. Bright means near."),
        (4.0, "At night, quantized Depth Anything smears",
         "YOLO26m-depth holds the scene together."),
        (8.0, "Outdoors, quantized YOLO26-depth runs out of range",
         "Its 8-bit output stops near 10 m. Depth Anything keeps its gradient."),
    ]),
    ("pipeline.mp4", 0.0, 8.0, [
        (0.0, "How it works",
         "Camera frame, NPU output, a percentile stretch, then a slice swept from near to far. "
         "The blue outline is ground truth."),
    ]),
    ("demo-modes.mp4", 0.0, 7.0, [
        (0.0, "Four ways to use a depth map",
         "The live demo's own renderers on a clip from an office."),
    ]),
]
CARDS = [("cost", 8.0), ("chart", 7.0), ("choose", 7.0), ("outro", 5.0)]

# Every video in four shapes, each composed for its frame (no letterbox, no blind crop).
# The box is where the content goes: for 9:16 it is the platforms' safe zone
# (220 px clear at the top, 440 at the bottom, 60 left, 140 right for their buttons).
SHAPES = {  # name: (frame W, frame H, content box x, y, w, h)
    "16x9": (1920, 1080, 0, 0, 1920, 1080),     # YouTube
    "4x3": (1440, 1080, 0, 0, 1440, 1080),      # embedded in markdown (Hackster, docs)
    "4x5": (1080, 1350, 48, 48, 984, 1254),     # LinkedIn, X and other feeds
    "9x16": (1080, 1920, 60, 220, 880, 1260),   # Shorts, Reels, TikTok
}


class Frames:
    def __init__(self, shape: str = "16x9", brand: str | None = None):
        self.FW, self.FH, self.bx, self.by, self.W, self.H = SHAPES[shape]
        self.shape = shape
        self.portrait = self.FH > self.FW
        self.wide = self.FW * 9 == self.FH * 16
        # Layouts are written in units of a 1080-wide portrait box or a 1080-high landscape frame.
        self.u = self.W / 1080 if self.portrait else self.H / 1080
        # Optional brand kit: its ground behind every frame (lap on 16:9, tall on 9:16, low on
        # 4:3 and 4:5; flat petrol without the kit) and the corner mark on it.
        B.use(brand)
        self.brand = B.kit()
        name = {"16x9": "lap", "9x16": "tall"}.get(shape, "low")
        self.bgp = np.asarray(B.ground((self.FW, self.FH), name))
        self.bgp_box = self.bgp[self.by:self.by + self.H, self.bx:self.bx + self.W]

    def frame(self, content: np.ndarray, card: bool = False, bug: bool = True) -> np.ndarray:
        """Place the content box in the full frame, on the ground."""
        if (self.W, self.H) == (self.FW, self.FH):
            out = content
        else:
            out = self.bgp.copy()
            out[self.by:self.by + self.H, self.bx:self.bx + self.W] = content
        # The mark, solid bone on the ground, bottom right (the clips never reach that corner).
        # On 9:16 the frame's corner is under the platform buttons, so it goes in the safe
        # zone's corner.
        if self.brand is not None and bug:
            im = Image.fromarray(out)
            m = round(0.06 * min(self.FW, self.FH))
            if self.shape == "9x16":
                self.brand.paste_mark(im, self.bx + self.W - self.px(20), self.by + self.H - self.px(20), "r")
            else:
                self.brand.paste_mark(im, self.FW - m, self.FH - m, "r")
            out = np.asarray(im)
        return out

    def px(self, v: float) -> int:
        return int(round(v * self.u))

    def f(self, weight: str, size: float):
        return R.font(weight, self.px(size))

    def text(self, d, xy, s, weight, size, col, a, anchor="ls"):
        if a > 0.01:
            d.text(xy, s, font=self.f(weight, size), fill=mix(T.PETROL, col, a), anchor=anchor)

    def hair(self, d, x1, y, x2, a):
        """A 2 px hairline between rows (the brand's rows, no cards)."""
        if a > 0.01:
            d.rectangle([x1, y, x2, y + max(1, self.px(2)) - 1], fill=mix(T.PETROL, T.LINE, a))

    # ---------------------------------------------------------- clip + caption
    def with_caption(self, clip: np.ndarray, title: str, line: str, a: float) -> np.ndarray:
        img = Image.fromarray(self.bgp_box.copy())
        d = ImageDraw.Draw(img)
        if self.portrait:
            # Title, the 4:3 clip full width, then the line, centered as one block.
            tf, lf = self.f("ExtraBold", 64), self.f("SemiBold", 40)
            tl, ll = wrap(title, tf, self.W - self.px(40)), wrap(line, lf, self.W - self.px(40))
            cw = self.W
            ch = cw * 3 // 4
            block = len(tl) * self.px(78) + self.px(30) + ch + self.px(40) + len(ll) * self.px(54)
            y = (self.H - block) / 2
            for j, s in enumerate(tl):
                d.text((self.W / 2, y + self.px(58) + j * self.px(78)), s, font=tf,
                       fill=mix(T.PETROL, T.TEXT, a), anchor="ms")
            y0 = round(y + len(tl) * self.px(78) + self.px(30))
            img.paste(Image.fromarray(clip).resize((cw, ch), Image.LANCZOS), (0, y0))
            ly = y0 + ch + self.px(40)
            for j, s in enumerate(ll):
                d.text((self.W / 2, ly + self.px(40) + j * self.px(54)), s, font=lf,
                       fill=mix(T.PETROL, T.TEXT_2, a), anchor="ms")
        elif self.wide:
            ch = self.H
            cw = ch * 4 // 3
            img.paste(Image.fromarray(clip).resize((cw, ch), Image.LANCZOS), (0, 0))
            x, w = cw + self.px(48), self.W - cw - self.px(96)
            tf, lf = self.f("ExtraBold", 44), self.f("SemiBold", 28)
            tl = wrap(title, tf, w)
            ll = wrap(line, lf, w)
            total = len(tl) * self.px(56) + self.px(28) + len(ll) * self.px(40)
            y = self.H / 2 - total / 2 + self.px(40)
            for s in tl:
                d.text((x, y), s, font=tf, fill=mix(T.PETROL, T.TEXT, a), anchor="ls")
                y += self.px(56)
            y += self.px(28)
            for s in ll:
                d.text((x, y), s, font=lf, fill=mix(T.PETROL, T.TEXT_2, a), anchor="ls")
                y += self.px(40)
        else:
            # 4:3: the caption in a band on top, the clip below it.
            tf, lf = self.f("ExtraBold", 44), self.f("SemiBold", 28)
            tl = wrap(title, tf, self.W - self.px(120))
            ll = wrap(line, lf, self.W - self.px(120))
            y = self.px(64)
            for s in tl:
                d.text((self.W / 2, y), s, font=tf, fill=mix(T.PETROL, T.TEXT, a), anchor="ms")
                y += self.px(54)
            y += self.px(2)
            for s in ll:
                d.text((self.W / 2, y), s, font=lf, fill=mix(T.PETROL, T.TEXT_2, a), anchor="ms")
                y += self.px(38)
            y0 = round(y - self.px(10))
            ch = self.H - y0
            cw = ch * 4 // 3
            img.paste(Image.fromarray(clip).resize((cw, ch), Image.LANCZOS), ((self.W - cw) // 2, y0))
        return np.asarray(img)

    def title(self, d, s, a, oy=0):
        y = self.px(130) if not self.portrait else oy + self.px(70)
        size = 60 if not self.portrait else 64
        for j, line in enumerate(wrap(s, self.f("ExtraBold", size), self.W - self.px(80))):
            self.text(d, (self.W / 2, y + j * self.px(76)), line, "ExtraBold", size, T.TEXT, a, anchor="ms")

    def cost(self, d, t):
        oy = (self.H - self.px(1250)) / 2 if self.portrait else 0
        self.title(d, "What each model costs on the NPU", ease(t / FADE), oy)
        rows = [(f"{R.pretty(s)[0]} {R.pretty(s)[1]}", R.invoke_ms(s)) for s in
                ("yolo26n-depth_576x768_w8a8", "yolo26m-depth_576x768_w8a8", "dav2s_518x392_w8a8",
                 "dav2s_518x392_float", "da3_518x518_float")]
        m = self.px(140) if not self.portrait else self.px(20)
        top = self.px(230) if not self.portrait else oy + self.px(270)
        step = self.px(140) if not self.portrait else self.px(175)
        bh = self.px(34)
        label_w = self.px(560) if not self.portrait else 0
        bx1 = m + label_w
        bx2 = self.W - m - self.px(220)
        top_ms = max(ms for _, ms in rows)
        for j, (name, ms) in enumerate(rows):
            a = ease((t - 0.3 - 0.25 * j) / FADE)
            grow = ease((t - 0.6 - 0.25 * j) / 1.0)
            y = top + j * step
            if self.portrait:
                self.text(d, (m, y), name, "Bold", 40, T.TEXT, a, anchor="ls")
                y += self.px(30)
            else:
                self.text(d, (m, y + self.px(56) / 2), name, "Bold", 34, T.TEXT, a, anchor="lm")
            w = (bx2 - bx1) * ms / top_ms * grow
            col = T.ACCENT if "w8a8" in name else T.HAZE
            if w >= 1:
                d.rectangle([bx1, y + (self.px(56) - bh) / 2, bx1 + w, y + (self.px(56) + bh) / 2],
                            fill=mix(T.PETROL, col, a))
            if grow > 0.05:
                self.text(d, (bx1 + w + self.px(20), y + self.px(56) / 2), f"{ms:.1f} ms", "Bold", 38,
                          T.ACCENT if "w8a8" in name else T.TEXT, a * ease((grow - 0.05) / 0.3),
                          anchor="lm")
        a = ease((t - 2.2) / FADE)
        note = "Invoke time, IQ-9075 NPU through the QNN delegate. Copper is quantized (w8a8)."
        y = top + len(rows) * step + self.px(30)
        for j, s in enumerate(wrap(note, self.f("SemiBold", 30), self.W - 2 * m)):
            self.text(d, (self.W / 2, y + j * self.px(44)), s, "SemiBold", 30, T.TEXT_2, a, anchor="ms")

    def chart(self, d, t, img):
        """The README chart (unmarked master, on its own ground), faded in; its edges feathered
        into this frame's ground where the shapes differ."""
        a = ease(t / FADE)
        if not hasattr(self, "_chart"):
            master = B.MASTERS / "speed-vs-accuracy.png"   # unmarked: the frame gets its own mark
            c = Image.open(master if master.exists() else R.IMAGES / "speed-vs-accuracy.png").convert("RGB")
            if self.portrait:
                w, h = self.W, round(c.height * self.W / c.width)
            else:
                h = self.H
                w = round(c.width * h / c.height)
                if w > self.W:
                    w, h = self.W, round(c.height * self.W / c.width)
            c = c.resize((w, h), Image.LANCZOS)
            f = self.px(48)
            ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / f, 0, 1)   # noqa: E731
            fx = ramp(w) if w < self.W else np.ones(w)
            fy = ramp(h) if h < self.H else np.ones(h)
            self._chart = (c, (fy[:, None] * fx[None, :]).astype(np.float32))
        c, feather = self._chart
        w, h = c.size
        x, y = (self.W - w) // 2, (self.H - h) // 2
        base = np.asarray(img)[y:y + h, x:x + w].astype(np.float32)
        k = (feather * a)[..., None]
        pic = (base + (np.asarray(c, np.float32) - base) * k).round().astype(np.uint8)
        img.paste(Image.fromarray(pic), (x, y))

    def choose(self, d, t):
        oy = (self.H - self.px(1300)) / 2 if self.portrait else 0
        self.title(d, "How to choose", ease(t / FADE), oy)
        rows = [("Fine detail", "Depth Anything V2-S",
                 "Best slicer accuracy by far. Apache-2.0. 41 ms quantized."),
                ("Steady, indoors", "YOLO26m-depth",
                 "Steadiest once quantized; loses almost nothing to w8a8. AGPL-3.0."),
                ("Throughput", "YOLO26n-depth",
                 "8.9 ms and 5.5 MB, room left on the NPU. Least stable.")]
        rows = [(k, n, s.replace("41 ms", f"{R.invoke_ms('dav2s_518x392_w8a8'):.0f} ms")
                 .replace("8.9 ms", f"{R.invoke_ms('yolo26n-depth_576x768_w8a8'):.1f} ms")) for k, n, s in rows]
        m = (self.px(140) if self.wide else self.px(80)) if not self.portrait else self.px(10)
        top = self.px(210) if not self.portrait else oy + self.px(200)
        h = self.px(220) if not self.portrait else self.px(340)
        gap = self.px(30)
        pad = self.px(4)
        for j, (need, name, why) in enumerate(rows):
            a = ease((t - 0.4 - 0.5 * j) / FADE)
            y = top + j * (h + gap)
            self.hair(d, m, y, self.W - m, a)
            if j == len(rows) - 1:
                self.hair(d, m, y + h + gap, self.W - m, a)
            if self.portrait:
                self.text(d, (m + pad, y + self.px(76)), need, "SemiBold", 36, T.TEXT_2, a)
                self.text(d, (m + pad, y + self.px(148)), name, "ExtraBold", 54, T.TEXT, a)
                for k, s in enumerate(wrap(why, self.f("SemiBold", 34), self.W - 2 * m - 2 * pad)):
                    self.text(d, (m + pad, y + self.px(216) + k * self.px(48)), s, "SemiBold", 34, T.TEXT_2, a)
            else:
                self.text(d, (m + pad, y + self.px(70)), need, "SemiBold", 30, T.TEXT_2, a)
                self.text(d, (m + pad, y + self.px(136)), name, "ExtraBold", 52, T.TEXT, a)
                self.text(d, (m + pad, y + self.px(186)), why, "SemiBold", 30, T.TEXT_2, a)

    def outro(self, d, t, img):
        cy = self.H / 2
        a = ease(t / FADE)
        size = 76 if not self.portrait else 72
        for j, s in enumerate(wrap("Monocular depth, four models side by side", self.f("ExtraBold", size),
                                   self.W - self.px(120))):
            self.text(d, (self.W / 2, cy - self.px(190) + j * self.px(88)), s, "ExtraBold", size, T.TEXT, a,
                      anchor="ms")
        self.text(d, (self.W / 2, cy - self.px(20) + (self.px(60) if self.portrait else 0)),
                  "Qualcomm Dragonwing IQ-9075, NPU through the QNN delegate", "SemiBold", 34 if not self.portrait
                  else 30, T.TEXT_2, a, anchor="ms")
        a = ease((t - 0.6) / FADE)
        f = self.f("Bold", 34)
        lines = [REPO] if not self.portrait else ["github.com/SamuelAlexander/", "dragonwing-monocular-depth"]
        tw = max(f.getlength(s) for s in lines)
        lh = self.px(52)
        y1 = cy + self.px(40) + (self.px(60) if self.portrait else 0)
        y2 = y1 + self.px(110) + (len(lines) - 1) * lh
        for j, s in enumerate(lines):
            yy = (y1 + y2) / 2 + (j - (len(lines) - 1) / 2) * lh
            d.text((self.W / 2, yy), s, font=f, fill=mix(T.PETROL, T.TEXT, a), anchor="mm")
        if a > 0.01:      # the reader's own code: a copper rule as long as its name
            ry = (y1 + y2) / 2 + (len(lines) - 1) / 2 * lh + self.px(34)
            d.rectangle([self.W / 2 - tw / 2, ry, self.W / 2 + tw / 2, ry + max(2, self.px(4)) - 1],
                        fill=mix(T.PETROL, T.ACCENT, a))
        a = ease((t - 1.2) / FADE)
        self.text(d, (self.W / 2, y2 + self.px(80)), "Free guide and code, Apache-2.0", "SemiBold", 34,
                  T.TEXT_2, a, anchor="ms")

    def card_frame(self, name: str, t: float, length: float) -> np.ndarray:
        img = Image.fromarray(self.bgp_box.copy())
        d = ImageDraw.Draw(img)
        if name == "chart":
            self.chart(d, t, img)
        elif name == "outro":
            self.outro(d, t, img)
        else:
            getattr(self, name)(d, t)
        out = np.asarray(img)
        tail = 0.8 if name == "outro" else 0.3
        fade = min(1.0, (length - t) / tail)
        if fade < 1.0:
            base = self.bgp_box.astype(np.float32)
            out = (base + (out - base) * max(0.0, fade)).astype(np.uint8)
        return out


def frames(fr: Frames):
    """Every frame of the video, in order."""
    for clip, start, length, caps in CLIPS:
        # The unmarked master when the README clip carries the corner mark (render_media.py --brand)
        path = B.MASTERS / clip if (B.MASTERS / clip).exists() else R.IMAGES / clip
        n = int(length * FPS)
        for k, f in enumerate(clip_frames(path, R.HW, R.HH, start, length)):
            if k >= n:
                break
            t = k / FPS
            cur = [c for c in caps if c[0] <= t][-1]
            nxt = [c for c in caps if c[0] > t]
            a = ease((t - cur[0]) / FADE)
            if nxt:
                a = min(a, ease((nxt[0][0] - t) / 0.25))
            if t > length - 0.25:
                a = min(a, ease((length - t) / 0.25))
            yield fr.frame(fr.with_caption(f, cur[1], cur[2], a))
    for name, length in CARDS:
        for k in range(int(length * FPS)):
            yield fr.frame(fr.card_frame(name, k / FPS, length), card=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", choices=list(SHAPES), default="16x9",
                    help="16x9 YouTube, 4x3 markdown, 4x5 feeds, 9x16 Shorts/Reels/TikTok")
    ap.add_argument("--vertical", action="store_true", help="same as --shape 9x16")
    ap.add_argument("--safe-zone", action="store_true", help="draw the 9:16 safe zone on previews")
    ap.add_argument("--brand", help="optional brand kit folder (tokens.py, logo/); or set BRAND_DIR")
    ap.add_argument("--preview", type=float, nargs="*", help="write PNG stills at these times (s) instead")
    a = ap.parse_args()
    fr = Frames("9x16" if a.vertical else a.shape, a.brand)
    W, H = fr.FW, fr.FH
    out = Path(a.out)
    if a.preview is not None:
        want = {int(round(s * FPS)): s for s in a.preview}
        for k, f in enumerate(frames(fr)):
            if k in want:
                p = out.with_name(f"{out.stem}_{want[k]:04.1f}s.png")
                im = Image.fromarray(f)
                if a.safe_zone:
                    ImageDraw.Draw(im).rectangle([fr.bx, fr.by, fr.bx + fr.W - 1, fr.by + fr.H - 1],
                                                 outline=(255, 60, 60), width=3)
                im.save(p)
                print(p)
                del want[k]
                if not want:
                    break
        return
    enc = R.Encoder(out, W, H, FPS, audio=True)
    for f in frames(fr):
        enc.write(f)
    enc.close()
    print(f"wrote {out}: {enc.n} frames, {enc.n / FPS:.1f} s")


if __name__ == "__main__":
    main()
