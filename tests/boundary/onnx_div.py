"""Run ONNX Div graphs natively against ONNX Runtime.

usage: onnx_div.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

An f32 Div (ATen true division) runs as a per-element node of the
synthesized kernels, with NumPy broadcasting and a constant scalar divisor
as an immediate, and must match ONNX Runtime's CPU provider within the
rounding of a division.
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


@case
def scalar_divisor():
    """x / sqrt(2), the GELU of a transformer, over a large tensor."""
    rng = np.random.default_rng(0x4A)
    check(cases.div(rng, (2, 1024, 640), (), name="scalar_divisor"))


@case
def broadcast_inputs():
    """Two inputs, the divisor broadcast along the leading and last axes."""
    rng = np.random.default_rng(0x4B)
    check(cases.div(rng, (2, 3, 4), (3, 1), constant_divisor=False, name="broadcast_inputs"))


@case
def fused_into_product():
    """Div between two per-element nodes fuses with them."""
    rng = np.random.default_rng(0x4C)
    nodes = [
        helper.make_node("Div", ["x", "d"], ["q"]),
        helper.make_node("Mul", ["q", "x"], ["y"]),
    ]
    check(
        cases.make_case(
            "fused_into_product",
            nodes,
            {"x": rng.standard_normal((4, 300)).astype(np.float32)},
            ["y"],
            {"d": np.array([1.4142135], np.float32)},
            tolerance=(0.0, 1e-6),
        )
    )


for name in selected or CASES:
    CASES[name]()
print(f"onnx_div=passed cases={len(selected or CASES)}")
