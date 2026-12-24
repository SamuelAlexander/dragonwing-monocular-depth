"""The largest value each quantized model can output, read from the file.

    ./venv/bin/python scripts/output_range.py models/*_w8a8*.tflite models/mixedcalib/*.tflite

A w8a8 graph's output is an 8-bit integer with a fixed scale and zero point, so
(255 - zero_point) * scale (uint8) or (127 - zero_point) * scale (int8) is the
ceiling no input can exceed. A float output is followed back through its
DEQUANTIZE to the integer tensor that feeds it. That is a property of the file, the same on any backend.
"""
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter

print(f"{'model':58s}{'dtype':>7s}{'min':>9s}{'max':>9s}")
for path in sys.argv[1:]:
    it = Interpreter(model_path=path)
    out_idx = it.get_output_details()[0]["index"]
    tensors = {t["index"]: t for t in it.get_tensor_details()}
    t = tensors[out_idx]
    # a float output is usually a DEQUANTIZE of the last integer tensor: follow it back
    for op in it._get_ops_details():
        if out_idx in op["outputs"] and op["op_name"] == "DEQUANTIZE":
            t = tensors[op["inputs"][0]]
    scale, zp = t["quantization"]
    if not scale:
        print(f"{path:58s}{'float':>7s}{'-':>9s}{'-':>9s}")
        continue
    info = np.iinfo(t["dtype"])
    lo, hi = (info.min - zp) * scale, (info.max - zp) * scale
    print(f"{path:58s}{np.dtype(t['dtype']).name:>7s}{lo:9.3f}{hi:9.3f}")
