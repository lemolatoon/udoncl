"""Write a batched ONNX MatMul with broadcast inputs or constant weights."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxscript import FLOAT, opset17 as op, script


@script()
def batched_matmul(x: FLOAT[2, 3, 5], weights: FLOAT[1, 5, 4]) -> FLOAT[2, 3, 4]:
    return op.MatMul(x, weights)


def constant_weights():
    rng = np.random.default_rng(0xA1)
    weights = rng.standard_normal((2, 3, 32, 8)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weights"], ["return_val"])],
        "batched_matmul_constant_weights",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 16, 32])],
        [helper.make_tensor_value_info("return_val", TensorProto.FLOAT, [2, 3, 16, 8])],
        [numpy_helper.from_array(weights, "weights")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


if __name__ == "__main__":
    model = constant_weights() if len(sys.argv) == 3 else batched_matmul.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
