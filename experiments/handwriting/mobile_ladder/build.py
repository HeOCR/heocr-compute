"""Build dense variants of the commercial mobile checkpoint using TRAIN activations only."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_dynamic, quantize_static
from onnxruntime.tools.convert_onnx_models_to_ort import OptimizationStyle, convert_onnx_models_to_ort
from PIL import Image
from torch import nn
from torch.nn import functional as F

from contract import checked, digest
from select_dev import reader, READER

SOURCE = "9963fb286a66c73fc036175250fe19f26fe2b4353f5b9fb999662f83b909efc7"
WEIGHTS = "757f38205e4ce935e9cafedee38fcfa5153a48553d8765ac1a8f139a51750d18"
TRAIN = "896f036d98946cbc97db6e0d490e92b6ce87e6a89f921e74f6fa20319a95d618"
# Hidden channels of the last two visual blocks, FFN hidden units per encoder, delay second x pool.
ARMS = {"early": (208, 768, False), "late": (320, 224, False),
        "regular": (256, 512, False), "delayed": (256, 512, True)}


def calibration(path):
    checked(reader.__file__, READER)
    data = json.loads(checked(path, TRAIN).read_bytes())
    if data["split"] != "TRAIN" or len(data["lines"]) != 20:
        raise ValueError("Unexpected calibration split")
    for row in data["lines"]:
        image = (path.parent / row["image"]).resolve()
        if row["split"] != "TRAIN" or not image.is_relative_to(path.parent.resolve()):
            raise ValueError("Invalid TRAIN path")
        with Image.open(checked(image, row["sha256"])) as im:
            for scale, spec in zip(reader.SCALES, row["scales"], strict=True):
                x = reader.line_pixels(im, scale)
                if scale != spec["scale"] or hashlib.sha256(x.tobytes()).hexdigest() != spec["input_f32le_sha256"]:
                    raise ValueError("Preprocessing drift")
                yield x


def load(source, weights):
    spec = importlib.util.spec_from_file_location("htr", checked(source, SOURCE))
    htr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(htr)
    state = torch.load(checked(weights, WEIGHTS), map_location="cpu", weights_only=True)
    model = htr.HTRVT(55, **state["architecture"])
    model.pos = htr.PositionalEncoding(256, max_len=512)
    model.load_state_dict(state["model"], strict=True)
    model.pos.pe.copy_(state["pos_encoding"])
    return model.eval()


class Export(nn.Module):
    """Batch-one pre-norm attention with a dynamic time axis for ONNX opset 17."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        model = self.model
        x = model.pos(model.proj(model.cnn(pixels)))
        for block in model.encoder.layers:
            a = block.self_attn
            projected = F.linear(block.norm1(x), a.in_proj_weight, a.in_proj_bias)
            shape = (1, -1, a.num_heads, a.head_dim)
            q, k, v = (z.reshape(shape).transpose(1, 2) for z in projected.chunk(3, -1))
            attention = ((q * a.head_dim ** -.5) @ k.transpose(-1, -2)).softmax(-1)
            x = x + a.out_proj((attention @ v).transpose(1, 2).reshape(1, -1, a.embed_dim))
            x = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
        return model.head(model.norm(x)).log_softmax(-1)


def moments(model, samples):
    # Collect the hidden representation before the second convolution / linear map.
    modules = [b.conv2 for b in model.cnn.blocks[3:]] + [b.linear2 for b in model.encoder.layers]
    gram = [0] * len(modules)

    def record(i, inputs):
        x = inputs[0]
        if x.ndim == 4:
            x = x.permute(0, 2, 3, 1)
        x = x.reshape(-1, x.shape[-1])
        gram[i] = gram[i] + (x.T @ x).double()

    hooks = [m.register_forward_pre_hook(lambda m, args, i=i: record(i, args)) for i, m in enumerate(modules)]
    try:
        for x in samples:
            Export(model)(torch.from_numpy(x))
    finally:
        for hook in hooks:
            hook.remove()
    return gram


def compress(first, second, gram, width, norm=None):
    """Rank by RMS contribution. Fold removed channels into their retained predictors."""
    if width == len(gram):
        return
    w = second.weight.movedim(1, 0).flatten(1)
    importance = gram.diag() * w.square().sum(1)
    keep = importance.topk(width).indices.sort().values
    remove = torch.ones(len(gram), dtype=torch.bool)
    remove[keep] = False
    g = gram[keep][:, keep]
    g.diagonal().add_(g.diag().mean() * 1e-3)
    beta = torch.linalg.solve(g, gram[keep][:, remove]).float()
    combined = w[keep] + beta @ w[remove]
    out = combined.reshape(width, second.weight.shape[0], *second.weight.shape[2:])
    second.weight = nn.Parameter(out.movedim(0, 1).contiguous())
    first.weight = nn.Parameter(first.weight[keep])
    if first.bias is not None:
        first.bias = nn.Parameter(first.bias[keep])
    if norm is not None:
        first.out_channels = second.in_channels = norm.num_features = width
        norm.weight = nn.Parameter(norm.weight[keep])
        norm.bias = nn.Parameter(norm.bias[keep])
        norm.running_mean = norm.running_mean[keep]
        norm.running_var = norm.running_var[keep]
    else:
        first.out_features = second.in_features = width


def variant(original, gram, cnn, sequence, delayed):
    model = copy.deepcopy(original)
    for i, block in enumerate(model.cnn.blocks[3:]):
        compress(block.conv1, block.conv2, gram[i], cnn, block.norm1)
    for i, block in enumerate(model.encoder.layers):
        compress(block.linear1, block.linear2, gram[i+2], sequence)
    if delayed:
        model.cnn.blocks[1].pool = nn.MaxPool2d((2, 1))
        model.cnn.blocks[2].pool = nn.MaxPool2d((2, 2))
    return model.eval()


class Calibration(CalibrationDataReader):
    def __init__(self, samples):
        self.rows = iter(samples)

    def get_next(self):
        row = next(self.rows, None)
        return None if row is None else {"pixels": row}


def export(model, samples, fp):
    wrapper = Export(model).eval()
    sample = torch.from_numpy(samples[0])
    torch.testing.assert_close(wrapper(sample), model(sample), atol=2e-4, rtol=3e-5)
    torch.onnx.export(wrapper, (sample,), fp, dynamo=False, opset_version=17, input_names=["pixels"],
                      output_names=["logprobs"], dynamic_axes={"pixels": {3: "width"}, "logprobs": {1: "frames"}})
    graph = onnx.load(fp)
    graph.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1
    graph.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 55
    onnx.checker.check_model(graph)
    onnx.save(graph, fp)
    runtime = ort.InferenceSession(str(fp), providers=["CPUExecutionProvider"])
    for x in (samples[0], samples[-1]):
        y, = runtime.run(None, {"pixels": x})
        np.testing.assert_allclose(y, model(torch.from_numpy(x)).numpy(), atol=2e-4, rtol=3e-5)


def quantize(fp, samples, name):
    conv = fp.parent / "conv.onnx"
    target = fp.parent / (name + ".onnx")
    quantize_static(fp, conv, Calibration(samples), op_types_to_quantize=["Conv"], per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    quantize_dynamic(conv, target, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True,
                     weight_type=QuantType.QInt8, extra_options={"MatMulConstBOnly": True})
    graph = onnx.load(target)
    graph.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1
    onnx.checker.check_model(graph)
    onnx.save(graph, target)
    os.environ["ORT_CONVERT_ONNX_MODELS_TO_ORT_OPTIMIZATION_LEVEL"] = "basic"
    convert_onnx_models_to_ort(target, optimization_styles=[OptimizationStyle.Fixed],
                                target_platform="arm", enable_type_reduction=True)
    for path in (target, target.with_suffix(".basic.ort")):
        print(path.name, path.stat().st_size, digest(path), flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "weights", "train", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("arms", nargs="+", choices=["parent", *ARMS])
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(10)
    torch.backends.mha.set_fastpath_enabled(False)
    samples = list(calibration(args.train))
    parent = load(args.source, args.weights)
    gram = moments(parent, samples) if set(args.arms) - {"parent"} else None
    args.out.mkdir(exist_ok=True)
    for name in args.arms:
        model = parent if name == "parent" else variant(parent, gram, *ARMS[name])
        fp = args.out / (name + "-float.onnx")
        export(model, samples, fp)
        if name != "parent":
            quantize(fp, samples, name)
    if {"regular", "delayed"} <= set(args.arms):
        verify_pair(args.out)


def verify_pair(root):
    a, b = (onnx.load(root / (tag + "-float.onnx")).graph for tag in ("regular", "delayed"))
    changes = [(x.op_type, y.op_type) for x, y in zip(a.node, b.node, strict=True) if x != y]
    if a.initializer != b.initializer or changes != [("MaxPool", "MaxPool")] * 2:
        raise ValueError("Expected identical student weights and exactly two changed pools")
    for tag in ("regular", "delayed"):
        if not 6_000_000 <= (root / (tag + ".basic.ort")).stat().st_size <= 7_000_000:
            raise ValueError("The serialized student is outside the planned size range")


if __name__ == "__main__":
    # ORT calibration and conversion create internal sessions as well.
    default = ort.SessionOptions

    def single_thread():
        options = default()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return options

    with patch.object(ort, "SessionOptions", single_thread):
        main()
