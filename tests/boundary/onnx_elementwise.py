"""Run ONNX per-element graphs natively against ONNX Runtime.

usage: onnx_elementwise.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

The per-element primitives of a decomposed normalization (an opset 14
LayerNorm export is ReduceMean, Sub, Pow, Add, Sqrt and Div) run as nodes
of the synthesized kernels with NumPy broadcasting, and must match ONNX
Runtime's CPU provider within the rounding of their f32 operations; a Pow
outside the exponents ATen computes exactly goes through
exp(y log |x|), within a few ulp for these magnitudes.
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


@case
def sqrt_values():
    """Square roots over many normal magnitudes, 0 and -0 (run_native
    requires finite results; the Device may flush denormals)."""
    rng = np.random.default_rng(0x5D)
    x = np.concatenate([
        np.exp(rng.uniform(-80.0, 80.0, 4096)).astype(np.float32),
        np.array([0.0, -0.0, 1.0, 4.0, 1.2e-38, 3.4e38], np.float32),
    ])
    node = helper.make_node("Sqrt", ["x"], ["y"])
    check(cases.make_case("sqrt_values", [node], {"x": x}, ["y"], tolerance=(0.0, 2.5e-7)))


@case
def sqrt_of_variance():
    """sqrt(variance + eps), fused with the Add before it."""
    rng = np.random.default_rng(0x5E)
    nodes = [helper.make_node("Add", ["v", "eps"], ["s"]), helper.make_node("Sqrt", ["s"], ["y"])]
    check(cases.make_case(
        "sqrt_of_variance", nodes, {"v": rng.uniform(0.0, 3.0, (1, 77, 1)).astype(np.float32)}, ["y"],
        {"eps": np.array(1e-5, np.float32)}, tolerance=(0.0, 2.5e-7)))


def pow_constant(name, x, exponent, tolerance):
    node = helper.make_node("Pow", ["x", "e"], ["y"])
    return cases.make_case(name, [node], {"x": x}, ["y"], {"e": np.array(exponent, np.float32)},
                           tolerance=tolerance)


@case
def pow_constant_exponents():
    """The exponents ATen's pow_tensor_scalar computes exactly (1, 2, 3,
    0.5, -0.5, -1, -2, 0) on negative and positive bases where they are
    defined, and others through exp(y log |x|) with the sign of an odd
    integer exponent."""
    rng = np.random.default_rng(0x5F)
    signed = rng.uniform(-4.0, 4.0, (3, 1000)).astype(np.float32)
    positive = rng.uniform(0.05, 4.0, (3, 1000)).astype(np.float32)
    exact = (0.0, 2.5e-7)
    for exponent, x, tolerance in (
        (1.0, signed, exact), (3.0, signed, (0.0, 4e-7)), (-1.0, signed, exact),
        (-2.0, signed, (0.0, 4e-7)), (0.5, positive, exact), (-0.5, positive, (0.0, 4e-7)),
        (0.0, signed, exact), (4.0, signed, (1e-6, 2e-6)), (-3.0, signed, (1e-6, 2e-6)),
        (1.7, positive, (1e-6, 2e-6)), (-2.25, positive, (1e-6, 2e-6)),
    ):
        label = str(exponent).replace("-", "m").replace(".", "p")
        check(pow_constant(f"pow_{label}", x, exponent, tolerance))


@case
def pow_broadcast_exponents():
    """Run-time exponents broadcast along the rows: integer-valued ones on
    signed bases, fractional ones on positive bases."""
    rng = np.random.default_rng(0x60)
    node = helper.make_node("Pow", ["x", "e"], ["y"])
    x = rng.uniform(-3.0, 3.0, (64, 16)).astype(np.float32)
    e = rng.integers(-3, 5, (16,)).astype(np.float32)
    check(cases.make_case("pow_integer_exponents", [node], {"x": x, "e": e}, ["y"], tolerance=(1e-6, 2e-6)))
    x = rng.uniform(0.1, 3.0, (64, 16)).astype(np.float32)
    e = rng.uniform(-2.5, 2.5, (64, 1)).astype(np.float32)
    check(cases.make_case("pow_fractional_exponents", [node], {"x": x, "e": e}, ["y"], tolerance=(1e-6, 2e-6)))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_elementwise=passed cases={len(selected or CASES)}")
