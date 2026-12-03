"""Run ONNX graphs whose outputs alias inputs or each other natively.

usage: onnx_graph_outputs.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

Every graph output has a buffer bound of its own. An output that is a
graph input (an Identity graph, or an operation the compiler folds away,
such as Pow(x, 1)), a constant (Pow(x, 0) folds to ones) or the same
tensor as an earlier output must still be written: the run copies it into
its bound buffer.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

import numpy as np
from onnx import helper

compiler, optimizer, frontend, runner, output = sys.argv[1:6]
selected = sys.argv[6:]
output = Path(output).resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_native_harness import Harness  # noqa: E402
import onnx_op_cases as cases  # noqa: E402

harness = Harness(compiler, optimizer, frontend, runner, output)
CASES = {}


def case(function):
    CASES[function.__name__] = function
    return function


def check(op_case):
    worst = cases.run_native(harness, op_case, output)
    assert worst == 0.0, (op_case.name, worst)
    print(f"{op_case.name}: equals ONNX Runtime")


@case
def identity():
    """The output is the input."""
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    check(cases.make_case("identity", [helper.make_node("Identity", ["x"], ["y"])], {"x": x}, ["y"]))


@case
def input_and_product():
    """One output is the input, another a product of it."""
    x = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
    nodes = [
        helper.make_node("Identity", ["x"], ["copy"]),
        helper.make_node("Mul", ["x", "x"], ["square"]),
    ]
    check(cases.make_case("input_and_product", nodes, {"x": x}, ["copy", "square"]))


@case
def repeated_output():
    """Two outputs of one computed tensor."""
    x = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
    nodes = [
        helper.make_node("Mul", ["x", "x"], ["square"]),
        helper.make_node("Identity", ["square"], ["again"]),
    ]
    check(cases.make_case("repeated_output", nodes, {"x": x}, ["square", "again"]))


@case
def constant_output():
    """The output folds to a constant: Pow(x, 0) is ones."""
    x = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
    nodes = [helper.make_node("Pow", ["x", "zero"], ["y"])]
    check(cases.make_case("constant_output", nodes, {"x": x}, ["y"], {"zero": np.array(0.0, np.float32)}))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_graph_outputs=passed cases={len(selected or CASES)}")
