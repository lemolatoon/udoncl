"""Run ONNX Resize graphs natively against ONNX Runtime.

usage: onnx_resize.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

A nearest Resize whose every axis is kept, upsampled or downsampled by an
integer factor (as its coordinate transformation and nearest rounding give
it, evaluated at compile time) compiles to a re-indexing Device node and
must equal ONNX Runtime's CPU provider exactly, also at the largest Device
buffer (8192 x 8192 words). Any other Resize is rejected at compile time.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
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
from onnx_native_harness import ROOT, Harness  # noqa: E402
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


def reject(op_case, diagnostic):
    model = op_case.save(output)
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/compile_onnx_mlir.py",
            model,
            "-o",
            output / f"{op_case.name}.mlir",
            "--frontend",
            frontend,
            "--lower-to-host",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0 and diagnostic in result.stderr, (op_case.name, result.stderr)
    print(f"{op_case.name}: rejected: {diagnostic}")


@case
def upsample_asymmetric_floor():
    """x2 as an opset 17 model exports it (upgraded to Resize 19) and as an
    opset 19 model."""
    rng = np.random.default_rng(0x2A)
    check(cases.resize_nearest(rng, (1, 3, 5, 4), (1, 1, 2, 2), name="upsample_asymmetric_floor"))
    check(cases.resize_nearest(rng, (2, 3, 5, 4), (1, 1, 2, 2), opset=19, name="upsample_opset19"))


@case
def upsample_half_pixel():
    """half_pixel with round_prefer_floor and pytorch_half_pixel with
    round_prefer_ceil give the same integer upsampling."""
    rng = np.random.default_rng(0x2B)
    check(
        cases.resize_nearest(
            rng,
            (1, 2, 4, 6),
            (1, 1, 2, 2),
            coordinate_transformation_mode="half_pixel",
            nearest_mode="round_prefer_floor",
            name="upsample_half_pixel",
        )
    )
    check(
        cases.resize_nearest(
            rng,
            (1, 2, 3, 3),
            (1, 1, 3, 3),
            coordinate_transformation_mode="pytorch_half_pixel",
            nearest_mode="round_prefer_ceil",
            name="upsample_pytorch_half_pixel",
        )
    )


@case
def downsample():
    """x0.5 with an offset of 0 and of 1 (half_pixel rounds the 0.5 tie
    down or up), and a kept axis next to a resized one."""
    rng = np.random.default_rng(0x2C)
    check(cases.resize_nearest(rng, (1, 2, 8, 6), (1, 1, 0.5, 1), name="downsample_asymmetric"))
    check(
        cases.resize_nearest(
            rng,
            (1, 2, 8, 6),
            (1, 1, 0.5, 0.5),
            coordinate_transformation_mode="half_pixel",
            nearest_mode="round_prefer_ceil",
            name="downsample_offset",
        )
    )


@case
def sizes():
    """The output extents given as sizes instead of scales."""
    rng = np.random.default_rng(0x2D)
    node = helper.make_node(
        "Resize",
        ["x", "", "", "sizes"],
        ["y"],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    )
    check(
        cases.make_case(
            "sizes",
            [node],
            {"x": rng.standard_normal((1, 2, 3, 5)).astype(np.float32)},
            ["y"],
            {"sizes": np.array([1, 2, 6, 10], np.int64)},
            tolerance=(0.0, 0.0),
        )
    )


@case
def largest_buffer():
    """A result of 256 x 512 x 512 = 67108864 words fills the largest Device
    buffer exactly."""
    rng = np.random.default_rng(0x2E)
    check(cases.resize_nearest(rng, (1, 256, 256, 256), (1, 1, 2, 2), name="largest_buffer"))


@case
def rejected():
    """Linear interpolation, and an align_corners mapping (rounding down
    x * 3 / 7) that is no integer upsampling."""
    rng = np.random.default_rng(0x2F)
    linear = helper.make_node("Resize", ["x", "", "scales"], ["y"], mode="linear")
    reject(
        cases.make_case(
            "linear",
            [linear],
            {"x": rng.standard_normal((1, 1, 4, 4)).astype(np.float32)},
            ["y"],
            {"scales": np.array([1, 1, 2, 2], np.float32)},
        ),
        "ONNX Resize with mode linear is not supported",
    )
    reject(
        cases.resize_nearest(
            rng,
            (1, 1, 4, 4),
            (1, 1, 2, 2),
            coordinate_transformation_mode="align_corners",
            nearest_mode="floor",
            name="align_corners",
        ),
        "ONNX Resize whose nearest mapping is not an integer up- or downsampling is not supported",
    )


for name in selected or CASES:
    CASES[name]()
print(f"onnx_resize=passed cases={len(selected or CASES)}")
