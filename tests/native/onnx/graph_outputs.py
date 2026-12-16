"""Build ONNX graphs with forwarded, aliased and constant outputs."""

from pathlib import Path
import sys

import onnx
from onnx import TensorProto, helper


def make_model(case):
    shape = [3, 4]
    initializers = []
    inputs = ["x"]
    if case == "identity":
        shape = [2, 3]
        nodes = [helper.make_node("Identity", ["x"], ["y"])]
        outputs = ["y"]
    elif case == "input_and_product":
        nodes = [
            helper.make_node("Identity", ["x"], ["copy"]),
            helper.make_node("Mul", ["x", "x"], ["square"]),
        ]
        outputs = ["copy", "square"]
    elif case == "repeated_output":
        nodes = [
            helper.make_node("Mul", ["x", "x"], ["square"]),
            helper.make_node("Identity", ["square"], ["again"]),
        ]
        outputs = ["square", "again"]
    elif case == "three_forwarded_inputs":
        inputs = ["a", "b", "c"]
        outputs = ["third", "first", "second"]
        nodes = [
            helper.make_node("Identity", ["c"], ["third"]),
            helper.make_node("Identity", ["a"], ["first"]),
            helper.make_node("Identity", ["b"], ["second"]),
        ]
    elif case == "constant_output":
        initializers = [helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])]
        nodes = [helper.make_node("Pow", ["x", "zero"], ["y"])]
        outputs = ["y"]
    else:
        raise ValueError(f"Unknown graph output fixture {case!r}")
    model = helper.make_model(
        helper.make_graph(
            nodes, case,
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in inputs],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in outputs],
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(make_model(sys.argv[2]), Path(sys.argv[1]))
