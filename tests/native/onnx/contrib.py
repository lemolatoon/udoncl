"""Author small ONNX graphs that exercise the LFM2 frontend rewrites."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def model(nodes, inputs, outputs, initializers=()):
    graph = helper.make_graph(nodes, "contrib", inputs, outputs, initializers)
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


def f32(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def i64(name, values):
    return helper.make_tensor(name, TensorProto.INT64, [len(values)], values)


def floats(directory, name, file, shape):
    values = np.fromfile(directory / file, dtype=np.float32).reshape(shape)
    return numpy_helper.from_array(values, name)


def rmsnorm(directory):
    hidden = (1, 1, 2048)
    return model(
        [
            helper.make_node("SimplifiedLayerNormalization", ["x", "w"], ["normed"], epsilon=1e-5),
            helper.make_node("Reshape", ["normed", "head_shape"], ["heads"]),
            helper.make_node("SimplifiedLayerNormalization", ["heads", "hw"], ["head_normed"], epsilon=1e-5),
            helper.make_node("Reshape", ["head_normed", "flat_shape"], ["flat"]),
            helper.make_node(
                "SkipSimplifiedLayerNormalization", ["flat", "flat", "w"], ["final"],
                domain="com.microsoft", epsilon=1e-5,
            ),
        ],
        [f32("x", hidden)],
        [f32("normed", hidden), f32("final", hidden)],
        [
            floats(directory, "w", "weight.f32", (2048,)),
            floats(directory, "hw", "head-weight.f32", (64,)),
            i64("head_shape", [1, 32, 64]),
            i64("flat_shape", hidden),
        ],
    )


def split():
    return model(
        [
            helper.make_node("Transpose", ["x"], ["columns"], perm=[0, 2, 1]),
            helper.make_node("Split", ["columns", "sizes"], ["b", "c", "h"], axis=1),
            helper.make_node("Mul", ["b", "h"], ["bx"]),
            helper.make_node("Neg", ["c"], ["negated"]),
        ],
        [f32("x", (1, 1, 96))],
        [f32("bx", (1, 32, 1)), f32("negated", (1, 32, 1))],
        [i64("sizes", [32, 32, 32])],
    )


def depthwise(directory):
    return model(
        [
            helper.make_node("Concat", ["past_conv", "bx"], ["window"], axis=2),
            helper.make_node("Conv", ["window", "w"], ["convolved"], group=64, kernel_shape=[3]),
            helper.make_node("Slice", ["convolved", "last", "end", "axis"], ["y"]),
            helper.make_node("Slice", ["window", "cache_start", "end", "axis"], ["present_conv"]),
        ],
        [f32("past_conv", (1, 64, 3)), f32("bx", (1, 64, 1))],
        [f32("y", (1, 64, 1)), f32("present_conv", (1, 64, 3))],
        [
            floats(directory, "w", "weight.f32", (64, 1, 3)),
            i64("last", [-1]),
            i64("cache_start", [-3]),
            i64("end", [2**63 - 1]),
            i64("axis", [2]),
        ],
    )


def rotary(directory, width):
    shape = (1, 1, width)
    return model(
        [
            helper.make_node(
                "RotaryEmbedding", ["x", "position_ids", "cos", "sin"], ["rotated"],
                domain="com.microsoft",
            )
        ],
        [f32("x", shape), helper.make_tensor_value_info("position_ids", TensorProto.INT64, (1, 1))],
        [f32("rotated", shape)],
        [
            floats(directory, "cos", "cos.f32", (128, 32)),
            floats(directory, "sin", "sin.f32", (128, 32)),
        ],
    )


if __name__ == "__main__":
    destination, variant = Path(sys.argv[1]), sys.argv[2]
    directory = destination.parent
    match variant:
        case "simplified_layer_norm":
            result = rmsnorm(directory)
        case "split":
            result = split()
        case "depthwise_conv":
            result = depthwise(directory)
        case "rotary_query":
            result = rotary(directory, 2048)
        case "rotary_key":
            result = rotary(directory, 512)
        case _:
            raise ValueError(f"Unknown contrib fixture {variant}")
    onnx.save(result, destination)
