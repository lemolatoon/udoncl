"""Run ONNX Gather graphs beyond the library kernel natively.

usage: onnx_gather.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

A Gather along axis 0 of a constant f32 table (a token embedding) whose
result is larger than the library gather kernel writes (16384 words) is a
re-indexing node of the synthesized kernels: each output element reads its
index (int64 or int32, a negative index counting from the end) and the
table row it names. It must equal ONNX Runtime.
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


def embedding(name, rows, width, indices):
    rng = np.random.default_rng(rows + width)
    table = rng.standard_normal((rows, width)).astype(np.float32)
    nodes = [
        helper.make_node("Gather", ["table", "ids"], ["rows"], axis=0),
        helper.make_node("Add", ["rows", "zero"], ["y"]),
    ]
    return cases.make_case(name, nodes, {"ids": indices}, ["y"],
                           {"table": table, "zero": np.zeros((1,), np.float32)})


@case
def int64_ids():
    """[3, 100] int64 ids into a [4096, 96] table: 28800 words, with the
    first and last rows and negative ids."""
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 4096, (3, 100)).astype(np.int64)
    ids[0, :4] = [0, 4095, -1, -4096]
    check(embedding("int64_ids", 4096, 96, ids))


@case
def int32_ids():
    """int32 ids, a three-dimensional result."""
    rng = np.random.default_rng(2)
    ids = rng.integers(-500, 500, (2, 2, 77)).astype(np.int32)
    check(embedding("int32_ids", 500, 64, ids))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_gather=passed cases={len(selected or CASES)}")
