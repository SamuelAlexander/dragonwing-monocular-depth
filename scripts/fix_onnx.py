#!/usr/bin/env python3
"""Strip value_info entries that duplicate graph inputs/outputs.

Ultralytics' `simplify=True` export runs onnxslim, which records shape info for
every tensor *including* the graph's own outputs. That is redundant rather than
wrong, but AI Hub's ONNX checker rejects it outright:

    Tensors {'output0'} occur in value_info but also in model IO.

Cheaper to drop the duplicates than to export unsimplified and hand the NPU
compiler a messier graph.

    ./venv/bin/python scripts/fix_onnx.py models/*.onnx
"""

import sys
from pathlib import Path

import onnx


def main() -> None:
    for arg in sys.argv[1:]:
        path = Path(arg)
        model = onnx.load(str(path))
        io_names = {v.name for v in model.graph.input} | {v.name for v in model.graph.output}

        dupes = [v for v in model.graph.value_info if v.name in io_names]
        if not dupes:
            print(f"{path.name}: already clean")
            continue

        for v in dupes:
            model.graph.value_info.remove(v)
        onnx.save(model, str(path))
        print(f"{path.name}: removed {len(dupes)} duplicate value_info "
              f"({', '.join(v.name for v in dupes)})")


if __name__ == "__main__":
    main()
