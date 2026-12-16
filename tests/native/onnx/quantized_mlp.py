"""Build the quantized gate, up and down projections of the decoder MLP."""

from pathlib import Path
import sys

import onnx
from onnx import TensorProto, helper

from quantized import packed


def make_model(directory):
    hidden, intermediate = 256, 8192
    initializers = [
        *packed(directory, "gate", intermediate, hidden, has_zero_point=False),
        *packed(directory, "up", intermediate, hidden, has_zero_point=False),
        *packed(directory, "down", hidden, intermediate, has_zero_point=False),
    ]

    def projection(activation, name, output, depth, columns):
        return helper.make_node(
            "MatMulNBits", [activation, name, f"{name}_scales"], [output],
            domain="com.microsoft", K=depth, N=columns, bits=4, block_size=32,
        )

    nodes = [
        projection("x", "gate", "g", hidden, intermediate),
        projection("x", "up", "u", hidden, intermediate),
        helper.make_node("Sigmoid", ["g"], ["s"]),
        helper.make_node("Mul", ["g", "s"], ["silu"]),
        helper.make_node("Mul", ["silu", "u"], ["h"]),
        projection("h", "down", "y", intermediate, hidden),
    ]
    graph = helper.make_graph(
        nodes,
        "quantized_gated_mlp",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, hidden])],
        [
            helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 1, intermediate]),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, hidden]),
        ],
        initializers,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    model = make_model(destination.parent)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)
