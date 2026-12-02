"""Run ONNX DequantizeLinear graphs natively against ONNX Runtime.

usage: onnx_dequantize.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

DequantizeLinear (ATen dequantize of a per-tensor or per-channel affine
quantized tensor) of a constant int8 or uint8 tensor computes
(x - zero_point) * scale in float32, with one scale and zero point for the
whole tensor or one per index of `axis`, and a zero point of 0 when it is
absent. It is a per-element node of the synthesized kernels that reads the
packed bytes of its static tensor and fuses like the other per-element
nodes; a Conv or MatMul reads the f32 weight it writes. Every other
DequantizeLinear (blocked, another element or scale type, a quantized
tensor that is not a constant) is rejected at compile time.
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


def case(function):
    CASES[function.__name__] = function
    return function


def check(op_case, exact=False):
    worst = cases.run_native(harness, op_case, output)
    if exact:
        assert worst == 0.0, (op_case.name, worst)
    print(f"{op_case.name}: matches ONNX Runtime, worst error {worst:.3g}")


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
    assert result.returncode != 0 and diagnostic in result.stderr, (op_case.name, result.stderr[-3000:])
    print(f"{op_case.name}: rejected: {diagnostic}")


def quantized(name, values, element):
    return helper.make_tensor(name, element, list(values.shape), values.ravel().tolist())


def dequantize_output(name, shape, element, scale_shape, *, axis=None, zero_point=True, opset=19, seed=0):
    """The graph output DequantizeLinear(q, scale[, zero_point]) of a
    constant q, added to a zero input so that the graph has an input."""
    rng = np.random.default_rng(seed)
    low, high = (-128, 127) if element == TensorProto.INT8 else (0, 255)
    dtype = np.int8 if element == TensorProto.INT8 else np.uint8
    values = rng.integers(low, high + 1, shape).astype(dtype)
    # The extremes of the type are in every tensor.
    values.ravel()[:2] = [low, high]
    initializers = {
        "q": quantized("q", values, element),
        "scale": rng.uniform(0.001, 0.05, scale_shape).astype(np.float32),
    }
    inputs = ["q", "scale"]
    if zero_point:
        zero = rng.integers(low, high + 1, scale_shape).astype(dtype)
        initializers["zero_point"] = quantized("zero_point", zero, element)
        inputs.append("zero_point")
    attributes = {} if axis is None else {"axis": axis}
    nodes = [
        helper.make_node("DequantizeLinear", inputs, ["w"], **attributes),
        helper.make_node("Add", ["w", "x"], ["y"]),
    ]
    return cases.make_case(
        name, nodes, {"x": np.zeros(shape, np.float32)}, ["y"], initializers, opset=opset, tolerance=(0.0, 0.0)
    )


@case
def per_axis_int8():
    """One scale and zero point per index of the middle axis (negative
    axis), the extremes -128 and 127 included."""
    check(dequantize_output("per_axis_int8", (3, 5, 7), TensorProto.INT8, (5,), axis=-2), exact=True)


@case
def per_axis_uint8_first_axis():
    """uint8 with one scale per output channel of a weight, opset 13."""
    check(
        dequantize_output("per_axis_uint8_first_axis", (6, 2, 3, 3), TensorProto.UINT8, (6,), axis=0, opset=13),
        exact=True,
    )


@case
def per_tensor_without_zero_point():
    """A scalar scale and no zero point (0), of an odd number of bytes."""
    check(
        dequantize_output(
            "per_tensor_without_zero_point", (5, 3, 3), TensorProto.INT8, (), zero_point=False, opset=10
        ),
        exact=True,
    )


@case
def per_tensor_one_element_scale():
    """A one-element 1-D scale and zero point quantize the whole tensor."""
    check(dequantize_output("per_tensor_one_element_scale", (4, 9), TensorProto.UINT8, (1,), axis=1), exact=True)


@case
def matmul_weight():
    """A per-column int8 MatMul weight with zero points, opset 21."""
    rng = np.random.default_rng(0xD1)
    check(cases.dequantize_matmul(rng, 3, 40, 24, axis=1, zero_point=True, name="matmul_weight"))


@case
def conv_weight():
    """A Conv beyond the library kernel (18432 input words) with a
    per-output-channel int8 weight (symmetric, no zero point), as a
    quantized decoder has."""
    rng = np.random.default_rng(0xD2)
    weight = rng.integers(-127, 128, (8, 8, 3, 3)).astype(np.int8)
    nodes = [
        helper.make_node("DequantizeLinear", ["q", "scale"], ["w"], axis=0),
        helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    check(
        cases.make_case(
            "conv_weight",
            nodes,
            {"x": rng.standard_normal((1, 8, 48, 48)).astype(np.float32)},
            ["y"],
            {
                "q": quantized("q", weight, TensorProto.INT8),
                "scale": rng.uniform(0.002, 0.01, (8,)).astype(np.float32),
            },
            opset=17,
            tolerance=(1e-5, 1e-4),
        )
    )


@case
def rejected():
    """Every variant outside the contract is a compile-time error."""
    rng = np.random.default_rng(0xD3)
    # Blocked quantization (opset 21 block_size). ONNX-MLIR's verifier
    # rejects a blocked scale; a block of one element passes it.
    for block, diagnostic in (
        (4, "'onnx.DequantizeLinear' op x_scale and x_zero_point 1-D tensor length must match"),
        (1, "ONNX DequantizeLinear with block_size 1 is not supported"),
    ):
        nodes = [
            helper.make_node("DequantizeLinear", ["q", "scale"], ["w"], axis=0, block_size=block),
            helper.make_node("Add", ["w", "x"], ["y"]),
        ]
        reject(
            cases.make_case(
                f"blocked_{block}",
                nodes,
                {"x": np.zeros((16,), np.float32)},
                ["y"],
                {
                    "q": quantized("q", rng.integers(-8, 8, (16,)).astype(np.int8), TensorProto.INT8),
                    "scale": np.full((16 // block,), 0.5, np.float32),
                },
                opset=21,
            ),
            diagnostic,
        )
    # int32 quantized values (opset 13 allows them without a zero point).
    nodes = [
        helper.make_node("DequantizeLinear", ["q", "scale"], ["w"]),
        helper.make_node("Add", ["w", "x"], ["y"]),
    ]
    reject(
        cases.make_case(
            "int32_values",
            nodes,
            {"x": np.zeros((4,), np.float32)},
            ["y"],
            {"q": np.arange(4, dtype=np.int32), "scale": np.float32(0.5)},
            opset=13,
        ),
        "ONNX DequantizeLinear of int32 values is not supported",
    )
    # Quantized values that are a graph input, not a constant.
    nodes = [
        helper.make_node("DequantizeLinear", ["q", "scale"], ["w"]),
        helper.make_node("Add", ["w", "x"], ["y"]),
    ]
    reject(
        cases.make_case(
            "runtime_values",
            nodes,
            {"q": np.arange(4, dtype=np.int8), "x": np.zeros((4,), np.float32)},
            ["y"],
            {"scale": np.float32(0.5)},
            opset=13,
        ),
        "ONNX DequantizeLinear of values that are not a constant is not supported",
    )
    # A float16 scale (opset 19) makes a float16 result.
    nodes = [
        helper.make_node("DequantizeLinear", ["q", "scale"], ["h"]),
        helper.make_node("Cast", ["h"], ["w"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["w", "x"], ["y"]),
    ]
    reject(
        cases.make_case(
            "float16_scale",
            nodes,
            {"x": np.zeros((4,), np.float32)},
            ["y"],
            {"q": np.arange(4, dtype=np.int8), "scale": np.float16(0.5)},
            opset=19,
        ),
        "ONNX DequantizeLinear with a float16 scale is not supported",
    )


for name in selected or CASES:
    CASES[name]()
print(f"onnx_dequantize=passed cases={len(selected or CASES)}")
