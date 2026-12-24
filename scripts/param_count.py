"""Count each float model's parameters: the elements of every constant float tensor.

    ./venv/bin/python scripts/param_count.py models/*_float.tflite > results/param_counts.log

Reads the .tflite flatbuffer directly, so it counts what was compiled, not what a
model card says. Integer constants (shapes, indices) are left out.
"""
import sys
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as S

FLOAT = {S.TensorType.FLOAT32, S.TensorType.FLOAT16}


def count(path: Path) -> int:
    m = S.Model.GetRootAsModel(path.read_bytes(), 0)
    seen, total = set(), 0
    for g in range(m.SubgraphsLength()):
        sg = m.Subgraphs(g)
        for t in range(sg.TensorsLength()):
            ten = sg.Tensors(t)
            b = ten.Buffer()
            if b in seen or ten.Type() not in FLOAT:
                continue
            buf = m.Buffers(b)
            if buf is None or (buf.DataLength() == 0 and buf.Size() == 0):
                continue
            seen.add(b)
            total += int(np.prod(ten.ShapeAsNumpy())) if ten.ShapeLength() else 1
    return total


if __name__ == "__main__":
    print("# constant float elements per model (scripts/param_count.py)")
    for p in sys.argv[1:]:
        n = count(Path(p))
        print(f"{Path(p).name}\t{n}\t{n / 1e6:.1f}M")
