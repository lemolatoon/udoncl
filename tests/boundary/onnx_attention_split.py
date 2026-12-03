"""Run an attention whose scores exceed one Device buffer natively.

usage: onnx_attention_split.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

Scores [1, 5, 4096, 4096] are 83886080 words, more than one Device buffer
(8192 x 8192). udoncl-split-onnx-oversized-batched-products computes the
MatMul, scale, Softmax and MatMul chain in chunks of four heads and one
head (16777216 score words each), so the attention runs on the Device and
must match ONNX Runtime.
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


@case
def uneven_chunks():
    rng = np.random.default_rng(0xA7)
    shape = (1, 5, 4096, 4)
    nodes = [
        helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", ["q", "kt"], ["s"]),
        helper.make_node("Mul", ["s", "scale"], ["m"]),
        helper.make_node("Softmax", ["m"], ["p"], axis=-1),
        helper.make_node("MatMul", ["p", "v"], ["y"]),
    ]
    op_case = cases.make_case(
        "uneven_chunks",
        nodes,
        {name: rng.standard_normal(shape).astype(np.float32) for name in ("q", "k", "v")},
        ["y"],
        {"scale": np.array([0.5], np.float32)},
        tolerance=(1e-5, 1e-4),
    )
    worst = cases.run_native(harness, op_case, output)
    print(f"uneven_chunks: matches ONNX Runtime, worst error {worst:.3g}")


for name in selected or CASES:
    CASES[name]()
print(f"onnx_attention_split=passed cases={len(selected or CASES)}")
