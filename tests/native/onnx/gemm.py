"""Write a Gemm fixture with constant weights and the selected bias shape."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


case = sys.argv[2]
cases = {
    "linear": (2, 32, 40, 0, 1, 1.0, 1.0, (40,)),
    "plain": (3, 24, 16, 0, 0, 1.0, 1.0, None),
    "transposed_a": (5, 12, 7, 1, 0, 0.5, 2.0, (5, 1)),
    "both_transposed": (4, 9, 6, 1, 1, 1.0, 1.0, (1, 6)),
    "scalar_bias": (4, 9, 6, 1, 1, 1.0, 1.0, ()),
    "full_bias": (6, 20, 10, 0, 1, 1.0, -1.5, (6, 10)),
    "time_embedding": (1, 320, 1280, 0, 1, 1.0, 1.0, (1280,)),
}
m, k, n, trans_a, trans_b, alpha, beta, bias_shape = cases[case]
left_shape = (k, m) if trans_a else (m, k)
right_shape = (n, k) if trans_b else (k, n)
rng = np.random.default_rng(0x6E)
weights = (rng.standard_normal(right_shape) / np.sqrt(k)).astype(np.float32)
inputs = ["a", "b"]
tensors = [numpy_helper.from_array(weights, "b")]
if bias_shape is not None:
    bias = np.asarray(rng.standard_normal(bias_shape), dtype=np.float32)
    tensors.append(numpy_helper.from_array(bias, "c"))
    inputs.append("c")
node = helper.make_node(
    "Gemm", inputs, ["return_val"], transA=trans_a, transB=trans_b, alpha=alpha, beta=beta
)
graph = helper.make_graph(
    [node],
    case,
    [helper.make_tensor_value_info("a", TensorProto.FLOAT, left_shape)],
    [helper.make_tensor_value_info("return_val", TensorProto.FLOAT, [m, n])],
    tensors,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
onnx.save(model, Path(sys.argv[1]))
