"""Write the unequal-head-split attention model used by the Native test."""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main():
    shape = [1, 5, 4096, 4]
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
              for name in ("q", "k", "v")]
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    nodes = [
        helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", ["q", "kt"], ["s"]),
        helper.make_node("Mul", ["s", "scale"], ["m"]),
        helper.make_node("Softmax", ["m"], ["p"], axis=-1),
        helper.make_node("MatMul", ["p", "v"], ["y"]),
    ]
    scale = numpy_helper.from_array(np.array([0.5], dtype=np.float32), name="scale")
    graph = helper.make_graph(nodes, "uneven_chunks", inputs, [output], [scale])
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[1])


if __name__ == "__main__":
    main()
