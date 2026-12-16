"""Author ONNX fusion trees used in Native Device comparisons."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SHAPE = (1, 4, 1, 64)
ROW = (1, 1, 1, 64)


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def index_tensor(name, values):
    return helper.make_tensor(name, TensorProto.INT64, [len(values)], values)


def constant_scale():
    return helper.make_tensor("scale", TensorProto.FLOAT, [], [0.125])


def rotation(directory):
    cos = np.fromfile(directory / "cos.f32", dtype=np.float32).reshape(ROW)
    sin = np.fromfile(directory / "sin.f32", dtype=np.float32).reshape(ROW)
    nodes = [
        helper.make_node("Mul", ["x", "cos"], ["xcos"]),
        helper.make_node("Slice", ["x", "half", "end", "last_axis"], ["high"]),
        helper.make_node("Slice", ["x", "zero", "half", "last_axis"], ["low"]),
        helper.make_node("Neg", ["high"], ["neg_high"]),
        helper.make_node("Concat", ["neg_high", "low"], ["turned"], axis=-1),
        helper.make_node("Mul", ["turned", "sin"], ["tsin"]),
        helper.make_node("Add", ["xcos", "tsin"], ["sum"]),
        helper.make_node("Mul", ["sum", "scale"], ["rotated"]),
    ]
    initializers = [
        numpy_helper.from_array(cos, "cos"),
        numpy_helper.from_array(sin, "sin"),
        constant_scale(),
        index_tensor("zero", [0]),
        index_tensor("half", [32]),
        index_tensor("end", [64]),
        index_tensor("last_axis", [-1]),
    ]
    return nodes, [value("x", SHAPE)], value("rotated", SHAPE), initializers


def gated():
    nodes = [
        helper.make_node("Sigmoid", ["x"], ["gate"]),
        helper.make_node("Mul", ["x", "gate"], ["activated"]),
        helper.make_node("Mul", ["activated", "y"], ["gated"]),
    ]
    return nodes, [value("x", SHAPE), value("y", SHAPE)], value("gated", SHAPE), []


def keys():
    nodes = [
        helper.make_node("Expand", ["k", "expanded_shape"], ["expanded"]),
        helper.make_node("Reshape", ["expanded", "merged_shape"], ["merged"]),
        helper.make_node("Transpose", ["merged"], ["transposed"], perm=[0, 2, 1]),
        helper.make_node("Mul", ["transposed", "scale"], ["keys"]),
    ]
    initializers = [
        index_tensor("expanded_shape", [1, 3, 4, 8]),
        index_tensor("merged_shape", [1, 12, 8]),
        constant_scale(),
    ]
    return nodes, [value("k", (1, 1, 4, 8))], value("keys", (1, 8, 12)), initializers


def mixed():
    nodes = [
        helper.make_node("Tanh", ["x"], ["squashed"]),
        helper.make_node("Relu", ["y"], ["rectified"]),
        helper.make_node("Mul", ["squashed", "rectified"], ["product"]),
        helper.make_node("Cos", ["x"], ["cosine"]),
        helper.make_node("Sin", ["cosine"], ["wave"]),
        helper.make_node("Add", ["product", "wave"], ["mixed"]),
    ]
    return nodes, [value("x", SHAPE), value("y", SHAPE)], value("mixed", SHAPE), []


def masked_softmax(rows, columns):
    shape = (1, rows, 1, columns)
    nodes = [
        helper.make_node("Add", ["x", "mask"], ["scores"]),
        helper.make_node("Softmax", ["scores"], ["masked"], axis=-1),
    ]
    return nodes, [value("x", shape), value("mask", (1, 1, 1, columns))], value("masked", shape), []


if __name__ == "__main__":
    destination, case = Path(sys.argv[1]), sys.argv[2]
    match case:
        case "rotated":
            nodes, inputs, output, initializers = rotation(destination.parent)
        case "gated":
            nodes, inputs, output, initializers = gated()
        case "keys":
            nodes, inputs, output, initializers = keys()
        case "mixed":
            nodes, inputs, output, initializers = mixed()
        case "masked":
            nodes, inputs, output, initializers = masked_softmax(4, 64)
        case "masked_two_pass":
            nodes, inputs, output, initializers = masked_softmax(32, 512)
        case _:
            raise ValueError(f"Unknown fusion fixture {case}")
    graph = helper.make_graph(nodes, case, inputs, [output], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)
