"""Check the prepared test data against the hashes this guide was measured with.

    ./venv/bin/python scripts/check_data.py           # check
    ./venv/bin/python scripts/check_data.py --write   # record (maintainers only)

PNGs are compared by their decoded pixels, not their bytes, because two PNG encoders
write the same image differently. Everything else is compared byte for byte.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "scripts" / "data_hashes.txt"
DIRS = ("test-data/nyu-rgb", "test-data/nyu-gt", "test-data/calib-mixed")


def digest(path: Path) -> str:
    if path.suffix == ".png":
        return hashlib.sha256(cv2.imread(str(path), cv2.IMREAD_UNCHANGED).tobytes()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    files = sorted(f for d in DIRS for f in (ROOT / d).glob("*") if f.is_file())
    if args.write:
        TABLE.write_text("".join(f"{digest(f)}  {f.relative_to(ROOT)}\n" for f in files))
        print(f"recorded {len(files)} files in {TABLE.relative_to(ROOT)}")
        return
    bad = 0
    for line in TABLE.read_text().splitlines():
        want, rel = line.split("  ", 1)
        f = ROOT / rel
        if not f.exists() or digest(f) != want:
            print(f"MISMATCH {rel}")
            bad += 1
    if bad:
        sys.exit(f"{bad} file(s) differ from the data this guide was measured on")
    print(f"ok {len(TABLE.read_text().splitlines())} test-data files match")


if __name__ == "__main__":
    main()
