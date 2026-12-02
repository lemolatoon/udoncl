"""Run ONNX normalization graphs natively against ONNX Runtime.

usage: onnx_normalization.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

LayerNormalization over trailing axes, InstanceNormalization (which the
frontend canonicalizes to a LayerNormalization over the spatial axes) and
the group normalization that PyTorch exports (Reshape to groups,
InstanceNormalization with unit scale and zero bias, Reshape back to the
Shape of the input, Mul and Add per channel) compile to Device graphs and
match ONNX Runtime's CPU provider. Rows longer than one fragment can loop
over run in two passes, with partial statistics per chunk of a row.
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
    print(f"{op_case.name}: matches ONNX Runtime, worst error {worst:.3g}")


def group_normalization(rng, shape, groups, epsilon, name):
    """torch.nn.GroupNorm as PyTorch exports it to ONNX."""
    channels = shape[1]
    nodes = [
        helper.make_node("Reshape", ["x", "group_shape"], ["grouped"]),
        helper.make_node("InstanceNormalization", ["grouped", "ones", "zeros"], ["normalized"], epsilon=epsilon),
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Reshape", ["normalized", "shape"], ["restored"]),
        helper.make_node("Mul", ["restored", "gamma"], ["scaled"]),
        helper.make_node("Add", ["scaled", "beta"], ["y"]),
    ]
    initializers = {
        "group_shape": np.array([0, groups, -1], np.int64),
        "ones": np.ones(groups, np.float32),
        "zeros": np.zeros(groups, np.float32),
        "gamma": rng.standard_normal((channels, 1, 1)).astype(np.float32),
        "beta": rng.standard_normal((channels, 1, 1)).astype(np.float32),
    }
    x = (rng.standard_normal(shape) * 2.0 + 0.5).astype(np.float32)
    return cases.make_case(name, nodes, {"x": x}, ["y"], initializers, tolerance=(1e-4, 1e-4))


@case
def layer_norm_last_axis():
    """A row of the last axis, per position."""
    check(cases.layer_normalization(np.random.default_rng(0x1A), (2, 5, 64), name="layer_norm_last_axis"))


@case
def layer_norm_trailing_axes():
    """Rows over the last two axes, scale and bias of their shape."""
    rng = np.random.default_rng(0x1B)
    check(cases.layer_normalization(rng, (2, 3, 4, 8), axis=2, epsilon=1e-6, name="layer_norm_trailing_axes"))


@case
def instance_norm():
    """InstanceNormalization: rows over the spatial axes per channel."""
    rng = np.random.default_rng(0x1C)
    check(cases.instance_normalization(rng, (2, 3, 5, 4), epsilon=1e-6, name="instance_norm"))


@case
def group_norm():
    """Group normalization with 4 groups of 2 channels of 8x8."""
    check(group_normalization(np.random.default_rng(0x1D), (1, 8, 8, 8), 4, 1e-6, "group_norm"))


@case
def group_norm_long_rows():
    """Group normalization whose rows of 2 x 256 x 256 = 131072 elements and
    of 4 x 256 x 256 = 262144 elements run in two passes."""
    rng = np.random.default_rng(0x1E)
    check(group_normalization(rng, (1, 64, 256, 256), 32, 1e-6, "group_norm_long_rows"))
    check(group_normalization(rng, (1, 32, 256, 256), 8, 1e-5, "group_norm_longer_rows"))


@case
def layer_norm_without_bias():
    """A LayerNormalization without its optional bias is rejected."""
    rng = np.random.default_rng(0x1F)
    node = helper.make_node("LayerNormalization", ["x", "scale"], ["y"], axis=-1)
    op_case = cases.make_case(
        "layer_norm_without_bias",
        [node],
        {"x": rng.standard_normal((2, 16)).astype(np.float32)},
        ["y"],
        {"scale": rng.standard_normal(16).astype(np.float32)},
    )
    model = op_case.save(output)
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/compile_onnx_mlir.py",
            model,
            "-o",
            output / "layer_norm_without_bias.mlir",
            "--frontend",
            frontend,
            "--lower-to-host",
        ],
        text=True,
        capture_output=True,
    )
    diagnostic = "ONNX LayerNormalization without a bias input is not supported"
    assert result.returncode != 0 and diagnostic in result.stderr, result.stderr
    print(f"layer_norm_without_bias: rejected: {diagnostic}")


for name in selected or CASES:
    CASES[name]()
print(f"onnx_normalization=passed cases={len(selected or CASES)}")
