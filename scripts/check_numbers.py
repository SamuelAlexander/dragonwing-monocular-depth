#!/usr/bin/env python3
"""Check that every measured number the README prints matches the file it came from.

The README's tables are typed by hand; the results are written by the scripts.
This re-derives each table cell, and each ratio the prose quotes, from:

  results/bench_log.csv   latency (bench.py, bench_all.sh on the board)
  results/accuracy.log    spearman, slicer and flood IoU (score.py)
  results/temporal.log    frame-to-frame churn (temporal.py)

and fails on the first number that no longer matches. Run by ./verify.

    ./venv/bin/python scripts/check_numbers.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILY = {"Depth Anything V2-S": "dav2s", "Depth Anything V3-S": "da3",
          "YOLO26n-depth": "yolo26n-depth", "YOLO26m-depth": "yolo26m-depth"}
PRED = {"Depth Anything V2-S": "dav2s", "Depth Anything V3-S": "da3",
        "YOLO26m-depth": "yolo26m", "YOLO26n-depth": "yolo26n"}

errors: list[str] = []


def check(what: str, printed: str, expected: str) -> None:
    if printed.strip("*` ") != expected:
        errors.append(f"{what}: README has {printed.strip()!r}, results give {expected!r}")


def table(readme: str, header_start: str) -> list[list[str]]:
    """Rows of the first Markdown table whose header row starts with header_start."""
    lines = readme.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(header_start):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip("|").split("|")])
            return rows
    errors.append(f"table not found: {header_start}")
    return []


def bench() -> dict[tuple[str, str, str], dict]:
    rows = {}
    log = ROOT / "results" / "bench_log.csv"
    with open(log) as f:
        for r in csv.DictReader(f):
            stem = Path(r["model"]).stem
            mode = r.get("htp_performance_mode") or ("default" if r["backend"] == "htp" else "")
            rows[(stem, r["backend"] + (r["threads"] or ""), mode)] = r
    return rows


def ms(r: dict, kind: str = "invoke") -> float:
    return float(r.get(f"{kind}_mean_ms") or r[f"{kind}_median_ms"])


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    b = bench()
    npu = {k[0]: v for k, v in b.items() if k[1] == "htp" and k[2] == "default"}

    # latency table
    for model, prec, inp, _size, inv, fps, e2e in table(readme, "| Model | Precision | Input |"):
        name = model.strip("*")
        stem = f"{FAMILY[name]}_{inp}_{prec.strip('*')}"
        r = npu.get(stem)
        if r is None:
            errors.append(f"no NPU bench row for {stem}")
            continue
        check(f"{stem} invoke", inv, f"{ms(r):.2f} ms")
        check(f"{stem} FPS", fps, f"{1000 / ms(r):.1f}")
        check(f"{stem} end to end", e2e, f"{ms(r, 'end_to_end'):.2f} ms")

    # CPU table
    for model, cpu8, cpu1, speedup in table(readme, "| Model | CPU, 8 threads |"):
        name, prec, inp = model.rsplit(" ", 2)
        stem = f"{FAMILY[name]}_{inp}_{prec}"
        n = ms(npu[stem])
        want = []
        for printed, key in ((cpu8, "cpu8"), (cpu1, "cpu1")):
            r = next((v for k, v in b.items() if k[0] == stem and k[1] == key), None)
            if r is None:
                if printed:
                    errors.append(f"{stem} {key}: README has {printed!r}, no bench row")
                continue
            check(f"{stem} {key}", printed, f"{ms(r):.2f} ms")
            want.append(f"{ms(r) / n:.1f}x")
        check(f"{stem} NPU speedup", speedup, " / ".join(want))

    # performance-mode table
    perf = {k[0]: v for k, v in b.items() if k[1] == "htp" and k[2] == "1"}
    for model, dflt, fast, fps, speedup in table(readme, "| Model | Default | Performance mode 1 |"):
        name, prec, inp = model.rsplit(" ", 2)
        stem = f"{FAMILY[name]}_{inp}_{prec}"
        if stem not in perf:
            errors.append(f"no performance-mode bench row for {stem}")
            continue
        check(f"{stem} default", dflt, f"{ms(npu[stem]):.2f} ms")
        check(f"{stem} perf 1", fast.strip("*"), f"{ms(perf[stem]):.2f} ms")
        check(f"{stem} perf 1 FPS", fps.strip("*"), f"{1000 / ms(perf[stem]):.1f}")
        check(f"{stem} perf 1 speedup", speedup, f"{ms(npu[stem]) / ms(perf[stem]):.1f}x")

    # accuracy table
    acc = {}
    for line in (ROOT / "results" / "accuracy.log").read_text().splitlines():
        m = re.match(r"^(\S+_npu)\s+([0-9.]+)\s+[0-9.]+\s+([0-9.]+%)\s+([0-9.]+%)", line)
        if m:
            acc[m.group(1)] = (f"{float(m.group(2)):.3f}", m.group(3), m.group(4))
    for model, sp, sl, fl in table(readme, "| Model | Spearman |"):
        name, prec = model.rsplit(" ", 1)
        key = f"{PRED[name]}_{prec}_npu"
        if key not in acc:
            errors.append(f"no accuracy row for {key}")
            continue
        for label, printed, want in zip(("spearman", "slicer", "flood"), (sp, sl, fl), acc[key]):
            check(f"{key} {label}", printed, want)

    # stability table: temporal.log names each model by its file
    STEM_LABEL = {"dav2s_518x392": "Depth Anything V2-S", "da3_518x518": "Depth Anything V3-S",
                  "yolo26n-depth_576x768": "YOLO26n-depth", "yolo26m-depth_576x768": "YOLO26m-depth"}
    churn = {}
    cur = None
    for line in (ROOT / "results" / "temporal.log").read_text().splitlines():
        m = re.match(r"^(\S+?)_(float|w8a8)\.tflite\s+\(", line)
        if m:
            cur = (STEM_LABEL[m.group(1)], m.group(2))
        m = re.match(r"^\s+churn\s+([0-9.]+%)", line)
        if m and cur:
            churn[cur] = m.group(1)
    for model, fc, wc, cost in table(readme, "| Model | Float churn |"):
        check(f"{model} float churn", fc, churn[(model, "float")])
        check(f"{model} w8a8 churn", wc, churn[(model, "w8a8")])
        ratio = float(churn[(model, "w8a8")][:-1]) / float(churn[(model, "float")][:-1])
        check(f"{model} cost of quantizing", cost, f"{ratio:.1f}x")

    # ratios and headline numbers the prose quotes
    inv = {k: ms(v) for k, v in npu.items()}
    claims = [
        (r"only \*\*([0-9.]+)x\*\* for V3", inv["da3_518x518_float"] / inv["da3_518x518_w8a8"], "{:.1f}"),
        (r"([0-9.]+)x for YOLO26m, ", inv["yolo26m-depth_576x768_float"] / inv["yolo26m-depth_576x768_w8a8"], "{:.1f}"),
        (r"([0-9.]+)x for YOLO26n, ", inv["yolo26n-depth_576x768_float"] / inv["yolo26n-depth_576x768_w8a8"], "{:.1f}"),
        (r"([0-9.]+)x for Depth Anything V2", inv["dav2s_518x392_float"] / inv["dav2s_518x392_w8a8"], "{:.1f}"),
        (r"and its invoke is ([0-9.]+)x faster", inv["dav2s_518x392_w8a8"] / inv["yolo26m-depth_576x768_w8a8"], "{:.1f}"),
        (r"its invoke is ([0-9.]+)x faster than quantized", inv["dav2s_518x392_w8a8"] / inv["yolo26n-depth_576x768_w8a8"], "{:.1f}"),
        (r"At ([0-9.]+) ms its invoke", inv["yolo26n-depth_576x768_w8a8"], "{:.2f}"),
        (r"from ([0-9.]+) to [0-9.]+ FPS", 1000 / inv["da3_518x518_float"], "{:.1f}"),
        (r"from [0-9.]+ to ([0-9.]+) FPS", 1000 / inv["yolo26n-depth_576x768_w8a8"], "{:.1f}"),
    ]
    for pattern, value, fmt in claims:
        m = re.search(pattern, readme)
        if not m:
            errors.append(f"claim not found: {pattern}")
            continue
        check(f"claim {pattern}", m.group(1), fmt.format(value))

    for e in errors:
        print("MISMATCH", e)
    if not errors:
        print("ok README numbers match results/")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
