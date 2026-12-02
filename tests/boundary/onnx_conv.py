"""Run ONNX Conv graphs through the ONNX Host pipeline against ONNX Runtime.

usage: onnx_conv.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

Every case is one Conv node with random inputs and weights. A Conv that
the Device convolution kernel (udondnn_large_convolution_forward) computes
must match ONNX Runtime's CPU provider, also with a bias, which an ONNX
Add after the convolution adds. A Conv beyond that kernel's limits (input,
filter or output words, products per output, asymmetric padding) runs as a
synthesized kernel and must match as well. An attribute neither path
computes must be rejected at compile time.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

compiler, optimizer, frontend, runner, output = sys.argv[1:6]
selected = sys.argv[6:]
output = Path(output).resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_native_harness import ROOT, Harness, Session  # noqa: E402

harness = Harness(compiler, optimizer, frontend, runner, output)
CASES = {}


def case(function):
    CASES[function.__name__] = function
    return function


def conv_model(name, input_shape, weight, bias=None, **attributes):
    """One Conv of `input_shape` with constant `weight` (and `bias`); the
    output shape is ONNX Runtime's."""
    inputs = ["x", "w"] + (["b"] if bias is not None else [])
    initializers = [numpy_helper.from_array(weight, "w")]
    if bias is not None:
        initializers.append(numpy_helper.from_array(bias, "b"))
    graph = helper.make_graph(
        [helper.make_node("Conv", inputs, ["y"], **attributes)],
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = output / f"{name}.onnx"
    onnx.save(model, path)
    return path


def compile_host(model, name):
    """The finalized Host module of `model`, or the compiler's diagnostics."""
    host = output / f"{name}.mlir"
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/compile_onnx_mlir.py",
            model,
            "-o",
            host,
            "--frontend",
            frontend,
            "--lower-to-host",
            "--static-data-directory",
            output / f"{name}-static",
        ],
        text=True,
        capture_output=True,
    )
    return host, result


def is_device_graph(host):
    pretty = subprocess.run([optimizer, host], text=True, capture_output=True, check=True).stdout
    return "udoncl.onnx_device_graph = true" in pretty


def expect_match(name, model, rng, tolerance=(1e-5, 1e-5)):
    """`model` compiles to a Device graph whose output matches ONNX Runtime:
    |got - want| <= absolute + relative * |want|."""
    reference = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    shape = reference.get_inputs()[0].shape
    x = rng.standard_normal(shape).astype(np.float32)
    (want,) = reference.run(None, {"x": x})
    host, result = compile_host(model, name)
    assert result.returncode == 0, (name, result.stderr)
    assert is_device_graph(host), name
    interpreted, kernels, _ = harness.load_library(host, output / f"{name}-static", name)
    session = Session(harness, name, interpreted, kernels)
    words = list(struct.unpack(f"<{x.size}I", x.tobytes()))
    assert session.bind(0, 0, session.buffer(len(words), words)) == 0
    pointer = session.buffer(want.size)
    assert session.bind(1, 0, pointer) == 0
    assert session.run() == 0
    saved = session.save(pointer, want.size, "y")
    session.execute()
    got = np.frombuffer(saved.read_bytes(), np.float32).reshape(want.shape)
    assert np.isfinite(got).all(), name
    error = np.abs(got - want)
    absolute, relative = tolerance
    assert (error <= absolute + relative * np.abs(want)).all(), (name, float(error.max()))
    print(f"{name}: matches ONNX Runtime, worst error {float(error.max()):.3g}")


def expect_rejected(name, model, diagnostic):
    """`model` does not compile, and the compiler says why."""
    _, result = compile_host(model, name)
    assert result.returncode != 0, f"{name}: compiled a Conv no path computes"
    assert diagnostic in result.stderr, (name, result.stderr)
    print(f"{name}: rejected: {diagnostic}")


def weights(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


@case
def within_limits():
    """3x3, pad 1 and stride 1, then a 1x1 Conv with stride 2: both within
    the Device kernel."""
    rng = np.random.default_rng(0xC0)
    expect_match(
        "within_limits",
        conv_model("within_limits", [1, 4, 8, 8], weights(rng, 8, 4, 3, 3), kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        rng,
    )
    expect_match(
        "within_limits_strided",
        conv_model("within_limits_strided", [1, 4, 8, 8], weights(rng, 3, 4, 1, 1), strides=[2, 2]),
        rng,
    )


@case
def large_input():
    """20000 input words: beyond the 16384 words the library kernel
    addresses, so a synthesized kernel computes it."""
    rng = np.random.default_rng(0xC1)
    expect_match(
        "large_input",
        conv_model("large_input", [1, 2, 100, 100], weights(rng, 1, 2, 3, 3), pads=[1, 1, 1, 1], strides=[2, 2]),
        rng,
    )


@case
def large_output():
    """32768 output words: beyond the 8192 x 2 words the library kernel
    launches."""
    rng = np.random.default_rng(0xC2)
    expect_match(
        "large_output",
        conv_model("large_output", [1, 1, 64, 64], weights(rng, 8, 1, 3, 3), pads=[1, 1, 1, 1]),
        rng,
    )


@case
def large_filter():
    """18432 filter words: beyond the 16384 words the library kernel
    addresses."""
    rng = np.random.default_rng(0xC3)
    expect_match(
        "large_filter",
        conv_model("large_filter", [1, 16, 4, 4], weights(rng, 128, 16, 3, 3), pads=[1, 1, 1, 1]),
        rng,
    )


@case
def long_reduction():
    """288 terms per output (32 channels x 3 x 3): beyond the 256 the
    library kernel sums. 512 channels give 4608 terms, the most a 3x3 Conv
    of a large image decoder sums."""
    rng = np.random.default_rng(0xC4)
    expect_match(
        "long_reduction",
        conv_model("long_reduction", [1, 32, 6, 6], weights(rng, 2, 32, 3, 3), pads=[1, 1, 1, 1]),
        rng,
    )
    expect_match(
        "long_reduction_512",
        conv_model("long_reduction_512", [1, 512, 4, 4], weights(rng, 4, 512, 3, 3), pads=[1, 1, 1, 1]),
        rng,
        tolerance=(1e-4, 1e-4),
    )


@case
def asymmetric_dilated():
    """Asymmetric padding, a stride and a dilation per axis, and two images:
    the library kernel takes symmetric padding only."""
    rng = np.random.default_rng(0xC8)
    expect_match(
        "asymmetric_dilated",
        conv_model(
            "asymmetric_dilated",
            [2, 3, 11, 9],
            weights(rng, 5, 3, 3, 2),
            pads=[2, 0, 1, 1],
            strides=[2, 1],
            dilations=[2, 3],
        ),
        rng,
    )


@case
def bias():
    """A bias input: udoncl-decompose-onnx-conv-bias adds it after the
    convolution, broadcast over the batch and the spatial axes."""
    rng = np.random.default_rng(0xC5)
    expect_match(
        "bias",
        conv_model("bias", [2, 4, 8, 8], weights(rng, 8, 4, 3, 3), weights(rng, 8), pads=[1, 1, 1, 1]),
        rng,
    )


@case
def grouped():
    """group 2: neither path splits the channels into groups."""
    rng = np.random.default_rng(0xC6)
    expect_rejected(
        "grouped",
        conv_model("grouped", [1, 4, 6, 6], weights(rng, 4, 2, 3, 3), group=2, pads=[1, 1, 1, 1]),
        "ONNX Conv with group 2 is not supported",
    )


@case
def same_padding():
    """auto_pad SAME_UPPER: neither path derives the padding."""
    rng = np.random.default_rng(0xC7)
    expect_rejected(
        "same_padding",
        conv_model("same_padding", [1, 2, 5, 5], weights(rng, 3, 2, 3, 3), auto_pad="SAME_UPPER", kernel_shape=[3, 3]),
        "ONNX Conv with auto_pad SAME_UPPER is not supported",
    )


for name in selected or CASES:
    CASES[name]()
print(f"onnx_conv=passed cases={len(selected or CASES)}")
