"""Write a MatMul that exceeds a library kernel bound or broadcasts both inputs."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


case = sys.argv[2]
cases = {
    "wide_output": ((1, 4096, 512), (512, 512), (1, 4096, 512), True),
    "attention_scores": ((1, 1, 4096, 64), (1, 1, 64, 4096), (1, 1, 4096, 4096), False),
    "long_reduction": ((1, 3, 40000), (40000, 5), (1, 3, 5), True),
    "broadcast_batches": ((2, 1, 512, 64), (3, 64, 512), (2, 3, 512, 512), False),
}
left, right, shape, constant_right = cases[case]
inputs = [helper.make_tensor_value_info("a", TensorProto.FLOAT, left)]
initializers = []
if constant_right:
    rng = np.random.default_rng(0x3A)
    initializers.append(
        numpy_helper.from_array(rng.standard_normal(right).astype(np.float32), "b")
    )
else:
    inputs.append(helper.make_tensor_value_info("b", TensorProto.FLOAT, right))

graph = helper.make_graph(
    [helper.make_node("MatMul", ["a", "b"], ["return_val"])],
    case,
    inputs,
    [helper.make_tensor_value_info("return_val", TensorProto.FLOAT, shape)],
    initializers,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
onnx.save(model, Path(sys.argv[1]))
