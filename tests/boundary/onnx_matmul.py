"""Run ONNX MatMul graphs beyond the library SGEMM kernels against ONNX Runtime.

usage: onnx_matmul.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

The arena SGEMM kernels launch at most 1048576 output words and reduce at
most 32768 products. A MatMul beyond them (the projections and attention
scores of a large image's self-attention) runs as a synthesized kernel that
sums the products of each output word in ascending order, with NumPy
broadcasting of the batch axes, and must match ONNX Runtime's CPU provider.
"""

from __future__ import annotations

import math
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


def matmul(name, rng, left, right, constant_right=True, tolerance=(1e-4, 1e-4)):
    """MatMul(a, b) with a scaled so that each output word is of order one."""
    k = left[-1]
    a = (rng.standard_normal(left) / math.sqrt(k)).astype(np.float32)
    b = rng.standard_normal(right).astype(np.float32)
    inputs = {"a": a}
    initializers = {}
    if constant_right:
        initializers["b"] = b
    else:
        inputs["b"] = b
    op_case = cases.make_case(
        name, [helper.make_node("MatMul", ["a", "b"], ["y"])], inputs, ["y"], initializers, tolerance=tolerance
    )
    worst = cases.run_native(harness, op_case, output)
    print(f"{name}: matches ONNX Runtime, worst error {worst:.3g}")


@case
def wide_output():
    """2097152 output words: a 4096-token projection of 512 features."""
    matmul("wide_output", np.random.default_rng(0x3A), (1, 4096, 512), (512, 512))


@case
def attention_scores():
    """16777216 output words: the scores of 4096 queries and keys of 64."""
    matmul("attention_scores", np.random.default_rng(0x3B), (1, 1, 4096, 64), (1, 1, 64, 4096), constant_right=False)


@case
def long_reduction():
    """40000 products per output word: beyond the 32768 the deep kernel
    reduces."""
    matmul("long_reduction", np.random.default_rng(0x3C), (1, 3, 40000), (40000, 5), tolerance=(1e-3, 1e-3))


@case
def broadcast_batches():
    """Batch axes that broadcast in both operands ([2, 1] and [3])."""
    matmul(
        "broadcast_batches",
        np.random.default_rng(0x3D),
        (2, 1, 512, 64),
        (3, 64, 512),
        constant_right=False,
    )


for name in selected or CASES:
    CASES[name]()
print(f"onnx_matmul=passed cases={len(selected or CASES)}")
