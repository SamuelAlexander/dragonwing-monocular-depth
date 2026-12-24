#!/usr/bin/env python3
"""Publish the middle run of each config: results/bench_sweeps.csv -> results/bench_log.csv.

    ./venv/bin/python scripts/bench_median.py

bench_sweeps.csv holds every run of bench_all.sh. For each model, backend, thread count and
performance mode this keeps the run whose mean invoke time is the median (the lower of the
two middle runs when the count is even), so every column of a row comes from the same run.
It prints the spread, which is how far apart two runs of the same file can read.
"""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    with open(RESULTS / "bench_sweeps.csv") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    runs: dict[tuple, list[dict]] = {}
    for r in rows:
        runs.setdefault((r["model"], r["backend"], r["threads"], r["htp_performance_mode"]), []).append(r)
    print(f"{'config':42s}{'runs':>5s}{'fastest':>9s}{'median':>9s}{'slowest':>9s}{'spread':>8s}   invoke mean, ms")
    with open(RESULTS / "bench_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        for group in runs.values():
            group.sort(key=lambda r: float(r["invoke_mean_ms"]))
            mid = group[(len(group) - 1) // 2]
            w.writerow(mid)
            lo, m, hi = (float(r["invoke_mean_ms"]) for r in (group[0], mid, group[-1]))
            print(f"{mid['label']:42s}{len(group):5d}{lo:9.2f}{m:9.2f}{hi:9.2f}{100 * (hi / lo - 1):7.1f}%")


if __name__ == "__main__":
    main()
