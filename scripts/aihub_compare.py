"""AI Hub's hosted IQ-9075 profiles against the board's own benchmark.

    ./venv/bin/python scripts/aihub_compare.py > results/aihub_compare.log

Reads the profile jobs saved as JSON in results/aihub_profiles/ (one file per job,
downloaded with qai_hub's ProfileJob.download_profile()) and the board rows in
results/bench_log.csv. Each job ID below is the profile job AI Hub ran for that
compiled model on its "Dragonwing IQ-9075 EVK" farm device.
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOBS = {  # profile job -> model stem, from the July 2026 compile runs
    "jpeyk6775": "dav2s_518x392_w8a8",
    "jpeyk6eo5": "dav2s_518x518_float",
    "jp06lo60p": "dav2s_518x518_w8a8",
    "jpym6oy4p": "da3_518x518_float",
    "jpym6o07p": "da3_518x518_w8a8",
    "j56wn760g": "yolo26n-depth_576x768_w8a8",
    "jpxxylz9p": "yolo26m-depth_576x768_float",
    "jp81zeox5": "yolo26m-depth_576x768_w8a8",
}


def board() -> dict[tuple[str, str], float]:
    rows = {}
    for r in csv.DictReader(open(ROOT / "results" / "bench_log.csv")):
        if r["backend"] == "htp":
            rows[(r["model"].removesuffix(".tflite"), r["htp_performance_mode"] or "default")] = \
                float(r["invoke_mean_ms"])
    return rows


def main() -> None:
    b = board()
    print("# AI Hub farm profile vs the board, invoke time in ms")
    print("# farm: results/aihub_profiles/<job>.json, estimated_inference_time")
    print("# board: results/bench_log.csv, invoke_mean_ms, htp_performance_mode default and 1\n")
    print(f"{'model':30s}{'job':>11s}{'farm':>9s}{'board':>9s}{'ratio':>7s}"
          f"{'perf 1':>9s}{'ratio':>7s}  layers on NPU")
    for job, stem in JOBS.items():
        d = json.loads((ROOT / "results" / "aihub_profiles" / f"{job}.json").read_text())
        assert d["device"] == "Dragonwing IQ-9075 EVK", (job, d["device"])
        p = d["profile"]
        farm = p["execution_summary"]["estimated_inference_time"] / 1000
        units = Counter(layer["compute_unit"] for layer in p["execution_detail"])
        npu = f"{units['NPU']} of {sum(units.values())}"
        dflt, fast = b.get((stem, "default")), b.get((stem, "1"))
        cells = [f"{dflt:9.2f}{dflt / farm:6.2f}x" if dflt else f"{'':16s}",
                 f"{fast:9.2f}{fast / farm:6.2f}x" if fast else f"{'':16s}"]
        print(f"{stem:30s}{job:>11s}{farm:9.2f}{cells[0]}{cells[1]}  {npu}")


if __name__ == "__main__":
    main()
