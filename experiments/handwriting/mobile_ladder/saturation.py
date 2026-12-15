"""Audit true activation clipping before rounding. Exact zero and endpoint hits are not clipping."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from contract import checked
from select_dev import read_dev, reader, READER


def inspect(graph, images):
    model = onnx.load(graph)
    initializers = {x.name: x for x in model.graph.initializer}
    taps = []
    outputs = {}

    def request(name, dtype=TensorProto.FLOAT):
        if name != "pixels" and name not in outputs:
            outputs[name] = helper.make_tensor_value_info(name, dtype, None)

    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            x, scale, zero = node.input
            scale, zero = (numpy_helper.to_array(initializers[n]) for n in (scale, zero))
            if scale.size != 1 or zero.size != 1:
                raise ValueError("Expected scalar activation parameters")
            taps.append((x, scale, zero))
            request(x)
        if node.op_type == "DynamicQuantizeLinear":
            x, = node.input
            _, scale, zero = node.output
            taps.append((x, scale, zero))
            request(x)
            request(scale)
            request(zero, TensorProto.UINT8)
    if not taps:
        raise ValueError("No activation quantizers")
    model.graph.output.extend(outputs.values())
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    clipped = np.zeros(len(taps), dtype=np.int64)
    seen = np.zeros_like(clipped)
    for image in images:
        pixels = reader.line_pixels(image, 1.0)
        values = dict(zip(outputs, session.run(list(outputs), {"pixels": pixels}), strict=True))
        values["pixels"] = pixels
        for i, (x, scale, zero) in enumerate(taps):
            if isinstance(scale, str):
                scale, zero = values[scale], values[zero]
            q = np.iinfo(zero.dtype)
            x = values[x]
            if not np.isfinite(x).all() or not float(scale.item()) > 0:
                raise ValueError("Invalid activations")
            # Only non-representable rounded codes count. Test half-steps using ties to even.
            low, high = q.min - int(zero.item()), q.max - int(zero.item())
            low_edge, high_edge = (low - .5) * scale, (high + .5) * scale
            clipped[i] += np.count_nonzero(x <= low_edge if low % 2 else x < low_edge)
            clipped[i] += np.count_nonzero(x >= high_edge if high % 2 else x > high_edge)
            seen[i] += x.size
    for dynamic in (False, True):
        indices = [i for i, (_, s, _) in enumerate(taps) if isinstance(s, str) == dynamic]
        if not indices:
            continue
        worst = max(indices, key=lambda i: clipped[i] / seen[i])
        print(json.dumps(dict(graph=graph.name, mode="dynamic" if dynamic else "static",
                              taps=len(indices), any_clipped=bool(clipped[indices].sum()),
                              worst_activation=taps[worst][0] if clipped[worst] else None,
                              above_one_per_thousand=bool(clipped[worst]*1000 > seen[worst]))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("graphs", type=Path, nargs="+")
    args = parser.parse_args()
    checked(reader.__file__, READER)
    images = [im for im, _ in read_dev(args.dev, args.pin)]
    for arm in args.graphs:
        inspect(arm, images)
