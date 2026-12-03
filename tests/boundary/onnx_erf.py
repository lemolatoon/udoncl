"""Run ONNX Erf graphs natively against ONNX Runtime.

usage: onnx_erf.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

An f32 Erf (ATen erf) runs as a per-element node of the synthesized
kernels. HLSL has no erf, so the kernel evaluates a polynomial x + x P(x^2)
for |x| <= 0.927734375 and 1 - exp(Q(|x|)) with the sign of x above it
(|x| clamped to 4, where erf rounds to 1 in float32); both are within
about 1.2 ulp of erf in float32. The cases cover both regions, their
boundary, saturation, signed zeros and infinities, and the exact GELU
of a transformer, against ONNX Runtime's CPU provider.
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


def erf_case(name, x, tolerance=(1e-7, 4e-7)):
    return cases.make_case(name, [helper.make_node("Erf", ["x"], ["y"])], {"x": x}, ["y"], tolerance=tolerance)


@case
def both_regions():
    """Uniform samples of [-5, 5] over 4 x 4096 words: both polynomial
    regions and saturation."""
    rng = np.random.default_rng(0xE1)
    check(erf_case("both_regions", rng.uniform(-5.0, 5.0, (4, 4096)).astype(np.float32)))


@case
def small_and_boundary():
    """Tiny magnitudes (relative accuracy), the region boundary and its
    neighbours, and the special values."""
    boundary = np.float32(0.927734375)
    special = [
        0.0, -0.0, 1e-30, -1e-30, 1e-7, -3e-5, 0.01, -0.25, 0.5,
        boundary, np.nextafter(boundary, np.float32(0)), np.nextafter(boundary, np.float32(2)),
        -boundary, 1.0, 2.0, -3.0, 3.9, 4.0, 10.0, -1e30,
    ]
    x = np.array(special * 8, dtype=np.float32)
    check(erf_case("small_and_boundary", x))


@case
def gelu():
    """The exact GELU of a transformer export: 0.5 x (1 + erf(x / sqrt 2))."""
    rng = np.random.default_rng(0xE2)
    nodes = [
        helper.make_node("Div", ["x", "root2"], ["scaled"]),
        helper.make_node("Erf", ["scaled"], ["e"]),
        helper.make_node("Add", ["e", "one"], ["shifted"]),
        helper.make_node("Mul", ["x", "shifted"], ["product"]),
        helper.make_node("Mul", ["product", "half"], ["y"]),
    ]
    check(
        cases.make_case(
            "gelu",
            nodes,
            {"x": (3.0 * rng.standard_normal((2, 77, 320))).astype(np.float32)},
            ["y"],
            {
                "root2": np.array(1.4142135, np.float32),
                "one": np.array(1.0, np.float32),
                "half": np.array(0.5, np.float32),
            },
            tolerance=(1e-6, 1e-6),
        )
    )


@case
def special_values():
    """erf(+-inf) = +-1 exactly, as far out as the clamp reaches."""
    x = np.array([np.inf, -np.inf, 7.0, -7.0], dtype=np.float32)
    check(erf_case("special_values", x, tolerance=(0.0, 0.0)))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_erf=passed cases={len(selected or CASES)}")
