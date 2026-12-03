"""Run ONNX ReduceMean graphs natively against ONNX Runtime.

usage: onnx_reduce_mean.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

An f32 ReduceMean (ATen mean.dim) is a row-reduction root of the
synthesized kernels: every output element sums its reduced elements in
ascending row-major order of the reduced coordinates and divides the sum by
their count. Any set of axes (the axes attribute of opsets 13 and earlier,
the constant axes input of opset 18), keepdims, an absent axes (every axis)
and noop_with_empty_axes (opset 18) follow the ONNX definition. A
ReduceMean whose axes are computed at run time, or that reduces more
elements than one synthesized loop counts, is rejected at compile time.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from onnx import TensorProto, helper

compiler, optimizer, frontend, runner, output = sys.argv[1:6]
selected = sys.argv[6:]
output = Path(output).resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_native_harness import Harness  # noqa: E402
import onnx_op_cases as cases  # noqa: E402

harness = Harness(compiler, optimizer, frontend, runner, output)
CASES = {}
TOLERANCE = (1e-6, 1e-5)


def case(function):
    CASES[function.__name__] = function
    return function


def check(op_case):
    worst = cases.run_native(harness, op_case, output)
    print(f"{op_case.name}: matches ONNX Runtime, worst error {worst:.3g}")


def reject(op_case, diagnostic):
    model = op_case.save(output)
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/compile_onnx_mlir.py", model, "-o", output / f"{op_case.name}.mlir",
         "--frontend", frontend, "--lower-to-host"],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0 and diagnostic in result.stderr, (op_case.name, result.stderr[-3000:])
    print(f"{op_case.name}: rejected: {diagnostic}")


def reduce_mean_13(name, shape, axes=None, keepdims=1, seed=0):
    rng = np.random.default_rng(seed)
    attributes = {"keepdims": keepdims}
    if axes is not None:
        attributes["axes"] = axes
    node = helper.make_node("ReduceMean", ["x"], ["y"], **attributes)
    x = rng.standard_normal(shape).astype(np.float32) + 0.5
    return cases.make_case(name, [node], {"x": x}, ["y"], opset=13, tolerance=TOLERANCE)


def reduce_mean_18(name, shape, axes, keepdims=1, noop=0, seed=0):
    rng = np.random.default_rng(seed)
    inputs = ["x"]
    initializers = {}
    if axes is not None:
        inputs.append("axes")
        initializers["axes"] = np.array(axes, np.int64)
    node = helper.make_node("ReduceMean", inputs, ["r"], keepdims=keepdims, noop_with_empty_axes=noop)
    # The Mul keeps an identity ReduceMean a computed output.
    add = helper.make_node("Mul", ["r", "two"], ["y"])
    initializers["two"] = np.full((1,), 2.0, np.float32)
    x = rng.standard_normal(shape).astype(np.float32)
    return cases.make_case(name, [node, add], {"x": x}, ["y"], initializers, opset=18, tolerance=TOLERANCE)


@case
def last_axis():
    """The mean of a LayerNorm export: the last axis, kept."""
    check(reduce_mean_13("last_axis", (1, 77, 64), axes=[-1]))


@case
def middle_axes():
    """Two axes that are not adjacent, dropped."""
    check(reduce_mean_13("middle_axes", (2, 3, 4, 5), axes=[1, 3], keepdims=0))


@case
def every_axis():
    """No axes: every axis, kept as ones."""
    check(reduce_mean_13("every_axis", (3, 5, 7)))


@case
def long_rows():
    """Rows of 4096 elements."""
    check(reduce_mean_13("long_rows", (8, 4096), axes=[1]))


@case
def axes_input():
    """Opset 18: the axes are a constant input; leading and middle axes."""
    check(reduce_mean_18("axes_input", (4, 6, 5), [0, -2], keepdims=0))


@case
def opset18_every_axis():
    """Opset 18 without axes reduces every axis."""
    check(reduce_mean_18("opset18_every_axis", (4, 6, 5), None, keepdims=1))


@case
def noop_with_empty_axes():
    """Opset 18: empty axes with noop_with_empty_axes is the identity."""
    check(reduce_mean_18("noop_with_empty_axes", (4, 6, 5), [], keepdims=1, noop=1))


@case
def rejected():
    """Axes that are not a constant, and a reduction beyond one loop."""
    rng = np.random.default_rng(7)
    # Shape inference cannot type a result of run-time axes, so the graph
    # declares it; its shape stays unknown to the compiler, which rejects
    # it before graph validation would ("needs constant axes").
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["x", "axes"], ["y"], keepdims=1)],
        "runtime_axes",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 5]),
         helper.make_tensor_value_info("axes", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    reject(cases.OpCase("runtime_axes", model, {}), "ONNX Host tensor requires a nonnegative static ranked shape")
    reject(
        reduce_mean_13("too_long", (1, 262144), axes=[1]),
        "ONNX ReduceMean of 262144 elements per output is beyond the Device reduction loop",
    )


for name in selected or CASES:
    CASES[name]()
print(f"onnx_reduce_mean=passed cases={len(selected or CASES)}")
