"""Run ONNX Gemm graphs natively against ONNX Runtime.

usage: onnx_gemm.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

Gemm computes alpha * op(A) op(B) + beta * C with op the transpose that
transA or transB selects and C broadcast unidirectionally to [M, N] (a
scalar, [N], [M, 1], [1, N] or [M, N]). PyTorch exports a Linear layer as
Gemm(x, W, b) with transB = 1 and a 1-D bias. Every combination must match
ONNX Runtime's CPU provider within the rounding of the sums.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

import numpy as np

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
def linear():
    """A Linear layer: transB = 1 with a 1-D bias of N elements."""
    rng = np.random.default_rng(0x6E)
    check(cases.gemm(rng, 2, 32, 40, trans_b=1, bias_shape=(40,), name="linear"))


@case
def plain():
    """No transposes and no bias."""
    rng = np.random.default_rng(0x6F)
    check(cases.gemm(rng, 3, 24, 16, trans_b=0, name="plain"))


@case
def transposed_a():
    """transA = 1 with a [M, 1] bias, alpha and beta."""
    rng = np.random.default_rng(0x70)
    check(cases.gemm(rng, 5, 12, 7, trans_a=1, trans_b=0, alpha=0.5, beta=2.0, bias_shape=(5, 1), name="transposed_a"))


@case
def both_transposed():
    """transA = transB = 1 with a [1, N] bias and a scalar bias."""
    rng = np.random.default_rng(0x71)
    check(cases.gemm(rng, 4, 9, 6, trans_a=1, trans_b=1, bias_shape=(1, 6), name="both_transposed"))
    check(cases.gemm(rng, 4, 9, 6, trans_a=1, trans_b=1, bias_shape=(), name="scalar_bias"))


@case
def full_bias():
    """A full [M, N] bias with beta."""
    rng = np.random.default_rng(0x72)
    check(cases.gemm(rng, 6, 20, 10, trans_b=1, beta=-1.5, bias_shape=(6, 10), name="full_bias"))


@case
def time_embedding():
    """The time embedding of a diffusion UNet: [1, 320] -> [1, 1280]
    (transB = 1, 1-D bias) beyond the library kernel's output words."""
    rng = np.random.default_rng(0x73)
    check(cases.gemm(rng, 1, 320, 1280, trans_b=1, bias_shape=(1280,), name="time_embedding"))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_gemm=passed cases={len(selected or CASES)}")
