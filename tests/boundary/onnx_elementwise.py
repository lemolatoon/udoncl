"""Run ONNX per-element graphs natively against ONNX Runtime.

usage: onnx_elementwise.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

The per-element primitives of a decomposed normalization (an opset 14
LayerNorm export is ReduceMean, Sub, Pow, Add, Sqrt and Div) run as nodes
of the synthesized kernels with NumPy broadcasting, and must match ONNX
Runtime's CPU provider within the rounding of their f32 operations.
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
    print(f"{op_case.name}: matches ONNX Runtime, worst error {worst:.3g}")


def binary(name, operation, a, b, *, constant_b=False, tolerance=(0.0, 1e-6)):
    inputs = {"a": a}
    initializers = {}
    if constant_b:
        initializers["b"] = b
    else:
        inputs["b"] = b
    node = helper.make_node(operation, ["a", "b"], ["y"])
    return cases.make_case(name, [node], inputs, ["y"], initializers, tolerance=tolerance)


@case
def sub_broadcast():
    """x - mean: a [1, 77, 64] input minus its [1, 77, 1] row means."""
    rng = np.random.default_rng(0x5B)
    check(binary("sub_broadcast", "Sub", rng.standard_normal((1, 77, 64)).astype(np.float32),
                 rng.standard_normal((1, 77, 1)).astype(np.float32)))


@case
def sub_constant():
    """A constant subtrahend broadcast along the leading axis, and a large
    tensor."""
    rng = np.random.default_rng(0x5C)
    check(binary("sub_constant", "Sub", rng.standard_normal((4, 20000)).astype(np.float32),
                 rng.standard_normal((20000,)).astype(np.float32), constant_b=True))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_elementwise=passed cases={len(selected or CASES)}")
