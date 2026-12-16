"""Write a Conv fixture with explicit shapes and operator attributes."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


case = sys.argv[2] if len(sys.argv) == 3 else "strided"
padding = {"pads": [1, 1, 1, 1]}
cases = {
    "strided": ((2, 4, 8, 8), (3, 4, 1, 1), (2, 3, 4, 4), {"strides": [2, 2]}),
    "padded": ((1, 4, 8, 8), (8, 4, 3, 3), (1, 8, 8, 8), padding),
    "large_input": (
        (1, 2, 100, 100), (1, 2, 3, 3), (1, 1, 50, 50),
        {**padding, "strides": [2, 2]},
    ),
    "large_output": ((1, 1, 64, 64), (8, 1, 3, 3), (1, 8, 64, 64), padding),
    "large_filter": ((1, 16, 4, 4), (128, 16, 3, 3), (1, 128, 4, 4), padding),
    "long_reduction": ((1, 32, 6, 6), (2, 32, 3, 3), (1, 2, 6, 6), padding),
    "long_reduction_512": ((1, 512, 4, 4), (4, 512, 3, 3), (1, 4, 4, 4), padding),
    "asymmetric_dilated": (
        (2, 3, 11, 9), (5, 3, 3, 2), (2, 5, 5, 7),
        {"pads": [2, 0, 1, 1], "strides": [2, 1], "dilations": [2, 3]},
    ),
    "bias": ((2, 4, 8, 8), (8, 4, 3, 3), (2, 8, 8, 8), padding),
    "grouped": ((1, 4, 6, 6), (4, 2, 3, 3), (1, 4, 6, 6), {**padding, "group": 2}),
    "same_padding": (
        (1, 2, 5, 5), (3, 2, 3, 3), (1, 3, 5, 5),
        {"auto_pad": "SAME_UPPER", "kernel_shape": [3, 3]},
    ),
}
input_shape, weight_shape, output_shape, attributes = cases[case]
rng = np.random.default_rng(0xC0)
weights = rng.standard_normal(weight_shape).astype(np.float32)
inputs = ["x", "weights"]
initializers = [numpy_helper.from_array(weights, "weights")]
if case == "bias":
    inputs.append("bias")
    initializers.append(
        numpy_helper.from_array(rng.standard_normal(weight_shape[0]).astype(np.float32), "bias")
    )
graph = helper.make_graph(
    [helper.make_node("Conv", inputs, ["return_val"], **attributes)],
    case,
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
    [helper.make_tensor_value_info("return_val", TensorProto.FLOAT, output_shape)],
    initializers,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
onnx.save(model, Path(sys.argv[1]))
