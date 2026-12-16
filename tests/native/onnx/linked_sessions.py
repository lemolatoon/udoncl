"""Generate the exact affine and Gather/Relu graphs used by the session test."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def save(path, graph):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def tensor(name, shape, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, shape)


def main(directory):
    shape = [1, 2, 4, 4]
    save(
        directory / "first.onnx",
        helper.make_graph(
            [
                helper.make_node("Mul", ["x", "two"], ["twice"]),
                helper.make_node("Add", ["twice", "one"], ["y"]),
            ],
            "first",
            [tensor("x", shape)],
            [tensor("y", shape)],
            [
                numpy_helper.from_array(np.array(2, np.float32), "two"),
                numpy_helper.from_array(np.array(1, np.float32), "one"),
            ],
        ),
    )
    table = np.arange(15, dtype=np.float32).reshape(5, 3) * 0.5 - 2.0
    save(
        directory / "second.onnx",
        helper.make_graph(
            [
                helper.make_node("Relu", ["a"], ["z"]),
                helper.make_node("Gather", ["table", "ids"], ["g"], axis=0),
            ],
            "second",
            [tensor("a", shape), tensor("ids", [2], TensorProto.INT64)],
            [tensor("z", shape), tensor("g", [2, 3])],
            [numpy_helper.from_array(table, "table")],
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
