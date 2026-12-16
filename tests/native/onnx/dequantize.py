"""Author constant affine and blocked DequantizeLinear graphs."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_dequantize(
    input_shape,
    output_shape,
    quantized,
    scale,
    zero_point,
    element,
    *,
    axis=None,
    block_size=None,
    opset=19,
    consumer="Add",
):
    affine = [("q", quantized)]
    inputs = ["q", "scale"]
    if zero_point is not None:
        affine.append(("zero_point", zero_point))
        inputs.append("zero_point")
    initializers = [numpy_helper.from_array(scale, "scale")]
    initializers += [
        helper.make_tensor(name, element, value.shape, value.reshape(-1).tolist())
        for name, value in affine
    ]
    attributes = {}
    if axis is not None:
        attributes["axis"] = axis
    if block_size is not None:
        attributes["block_size"] = block_size
    reader_attributes = {}
    if consumer == "Conv":
        reader_attributes = {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}
    nodes = [
        helper.make_node("DequantizeLinear", inputs, ["weight"], **attributes),
        helper.make_node(consumer, ["x", "weight"], ["y"], **reader_attributes),
    ]
    graph = helper.make_graph(
        nodes,
        "dequantize",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


def fixture(
    destination, input_shape, weight_shape, scale_shape, element, *,
    has_zero_point=False, output_shape=None, **options
):
    directory = destination.parent
    weights = np.fromfile(directory / "weights.i32", dtype=np.int32).reshape(weight_shape)
    scale = np.fromfile(directory / "scale.f32", dtype=np.float32).reshape(scale_shape)
    zeros = None
    if has_zero_point:
        zeros = np.fromfile(directory / "zero-point.i32", dtype=np.int32).reshape(scale_shape)
    return make_dequantize(
        input_shape, output_shape or input_shape, weights, scale, zeros, element, **options
    )


if __name__ == "__main__":
    destination, variant = Path(sys.argv[1]), sys.argv[2]
    match variant:
        case "per_axis_int8":
            model = fixture(
                destination, (3, 5, 7), (3, 5, 7), (5,), TensorProto.INT8, axis=-2, has_zero_point=True
            )
        case "per_axis_uint8":
            model = fixture(
                destination, (6, 2, 3, 3), (6, 2, 3, 3), (6,), TensorProto.UINT8,
                axis=0, opset=13, has_zero_point=True,
            )
        case "no_zero_point":
            model = fixture(destination, (5, 3, 3), (5, 3, 3), (), TensorProto.INT8, opset=10)
        case "one_element_scale":
            model = fixture(
                destination, (4, 9), (4, 9), (1,), TensorProto.UINT8, axis=1, has_zero_point=True
            )
        case "matmul_weight":
            model = fixture(
                destination, (3, 40), (40, 24), (24,), TensorProto.INT8,
                axis=1, opset=21, consumer="MatMul", output_shape=(3, 24), has_zero_point=True,
            )
        case "conv_weight":
            model = fixture(
                destination, (1, 8, 48, 48), (8, 8, 3, 3), (8,), TensorProto.INT8,
                axis=0, opset=17, consumer="Conv",
            )
        case "blocked_int4":
            model = fixture(
                destination, (96, 7), (96, 7), (3, 7), TensorProto.INT4, axis=0, block_size=32, opset=21
            )
        case "blocked_uint4":
            model = fixture(
                destination, (5, 48), (5, 48), (5, 3), TensorProto.UINT4,
                axis=1, block_size=16, opset=21, has_zero_point=True,
            )
        case "blocked_partial":
            model = fixture(
                destination, (2, 10, 4), (2, 10, 4), (2, 4, 4), TensorProto.INT8,
                axis=1, block_size=3, opset=21, has_zero_point=True,
            )
        case "blocked_matmul":
            model = fixture(
                destination, (3, 64), (64, 24), (2, 24), TensorProto.INT4,
                axis=0, block_size=32, opset=21, consumer="MatMul", output_shape=(3, 24),
            )
        case _:
            raise ValueError(f"Unknown DequantizeLinear fixture {variant}")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)
