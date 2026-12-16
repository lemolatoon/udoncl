"""Author the operator and exported-pattern normalization graphs."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_model(directory, shape, operation, epsilon, *, axis=None, groups=None):
    parameter_shape = shape[axis:] if axis is not None else (shape[1],)
    if groups is not None:
        parameter_shape = (shape[1], 1, 1)
    scale = np.fromfile(directory / "scale.f32", dtype=np.float32).reshape(parameter_shape)
    bias = np.fromfile(directory / "bias.f32", dtype=np.float32).reshape(parameter_shape)
    initializers = [
        numpy_helper.from_array(scale, "scale"),
        numpy_helper.from_array(bias, "bias"),
    ]
    if groups is None:
        attributes = {"epsilon": epsilon}
        if axis is not None:
            attributes["axis"] = axis
        nodes = [helper.make_node(operation, ["x", "scale", "bias"], ["y"], **attributes)]
    else:
        initializers += [
            helper.make_tensor("group_shape", TensorProto.INT64, [3], [0, groups, -1]),
            helper.make_tensor("ones", TensorProto.FLOAT, [groups], [1.0] * groups),
            helper.make_tensor("zeros", TensorProto.FLOAT, [groups], [0.0] * groups),
        ]
        nodes = [
            helper.make_node("Reshape", ["x", "group_shape"], ["grouped"]),
            helper.make_node(
                "InstanceNormalization", ["grouped", "ones", "zeros"], ["normalized"], epsilon=epsilon
            ),
            helper.make_node("Shape", ["x"], ["shape"]),
            helper.make_node("Reshape", ["normalized", "shape"], ["restored"]),
            helper.make_node("Mul", ["restored", "scale"], ["scaled"]),
            helper.make_node("Add", ["scaled", "bias"], ["y"]),
        ]
    graph = helper.make_graph(
        nodes,
        "normalization",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


if __name__ == "__main__":
    destination, variant = Path(sys.argv[1]), sys.argv[2]
    directory = destination.parent
    match variant:
        case "layer_last_axis":
            model = build_model(directory, (2, 5, 64), "LayerNormalization", 1e-5, axis=-1)
        case "layer_trailing_axes":
            model = build_model(directory, (2, 3, 4, 8), "LayerNormalization", 1e-6, axis=2)
        case "instance":
            model = build_model(directory, (2, 3, 5, 4), "InstanceNormalization", 1e-6)
        case "group":
            model = build_model(directory, (1, 8, 8, 8), "InstanceNormalization", 1e-6, groups=4)
        case "group_long_rows":
            model = build_model(directory, (1, 64, 256, 256), "InstanceNormalization", 1e-6, groups=32)
        case "group_longer_rows":
            model = build_model(directory, (1, 32, 256, 256), "InstanceNormalization", 1e-5, groups=8)
        case _:
            raise ValueError(f"Unknown normalization fixture {variant}")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)
