"""Generate the ONNX tiled attention graph shared by structural and Native tests."""

import sys

import onnx
from onnx import TensorProto, helper

KEYS = 1024
DEPTH = 4


def write_model(path, rows):
    def shaped(name, dimensions):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, *dimensions])

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["query", "key"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["probability"], axis=-1),
            helper.make_node("MatMul", ["probability", "value"], ["attention"]),
            helper.make_node("Relu", ["attention"], ["result"]),
        ],
        "tiled_attention",
        [shaped("query", [rows, DEPTH]), shaped("key", [DEPTH, KEYS]), shaped("value", [KEYS, DEPTH])],
        [shaped("result", [rows, DEPTH])],
    )
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=8),
        path,
    )


if __name__ == "__main__":
    write_model(sys.argv[1], int(sys.argv[2]))
