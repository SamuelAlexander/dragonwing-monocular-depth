"""Build test-data/calib-mixed/, the calibration set of Step 3's mixed experiment.

    ./venv/bin/python scripts/make_calib_mixed.py

12 of the NYU frames (the first 12 by name), 4 daylight frames from the market-street
clip and 8 from the night market, each clip sampled at evenly spaced frames. Needs
test-data/nyu-rgb/ and the two Pexels clips, which scripts/fetch_assets.sh provides.
"""
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
TD = ROOT / "test-data"
OUT = TD / "calib-mixed"
CLIPS = (("day", "market-crowd.mp4", 4), ("night", "night-market.mp4", 8))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for png in sorted((TD / "nyu-rgb").glob("*.png"))[:12]:
        shutil.copy(png, OUT / png.name)
    for prefix, clip, count in CLIPS:
        cap = cv2.VideoCapture(str(TD / clip))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = {int((k + 0.5) * n / count): k for k in range(count)}
        i = 0
        while wanted:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"{clip} ended at frame {i}; is it the Pexels original?")
            if i in wanted:
                cv2.imwrite(str(OUT / f"{prefix}{wanted.pop(i):02d}.png"), frame)
            i += 1
    print(f"wrote {len(list(OUT.glob('*.png')))} frames to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
