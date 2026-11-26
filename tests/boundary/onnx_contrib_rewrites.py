"""Run ONNX Runtime contrib operators through the UdonCL rewrites natively.

usage: onnx_contrib_rewrites.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT [CASE...]

Every case is a small ONNX graph around one contrib or decomposed operator
of the LFM2 decoder, with random inputs and weights. ONNX Runtime's CPU
provider is the reference. The graph goes through the ONNX Host pipeline
(the rewrite passes turn the operator into ops UdonCL lowers), the
generated Host is interpreted and its Device work runs on the native
renderer and the CPU builds of the library kernels
(onnx_native_harness.py). Every output must match ONNX Runtime within the
tolerance the case states, which is the float rounding of a different but
equivalent summation order unless the case says otherwise.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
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
from onnx_native_harness import Harness, Session, read_words  # noqa: E402

harness = Harness(compiler, optimizer, frontend, runner, output)
OPSETS = [helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
CASES = {}


def case(function):
    CASES[function.__name__] = function
    return function


def save_model(name, nodes, inputs, outputs, initializers):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=OPSETS)
    model.ir_version = 10
    path = output / f"{name}.onnx"
    onnx.save(model, path)
    return path


def tensor(name, values):
    return numpy_helper.from_array(np.asarray(values), name)


def value(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def words_of(array):
    """The Device words of a tensor: float32 bit patterns, int64 as two."""
    array = np.ascontiguousarray(array)
    if array.dtype == np.int64:
        return list(struct.unpack(f"<{array.size * 2}I", array.tobytes()))
    return list(struct.unpack(f"<{array.size}I", array.astype(np.float32).tobytes()))


def run_case(name, model, feeds, tolerance, arguments=()):
    """Compiles `model`, runs it once with `feeds` and compares every output
    with ONNX Runtime: |got - want| <= absolute + relative * |want|."""
    reference = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    expected = reference.run(None, feeds)
    host, kernels, _ = harness.compile_library(model, name, list(arguments))
    session = Session(harness, name, host, kernels)
    for index, item in enumerate(reference.get_inputs()):
        words = words_of(feeds[item.name])
        assert session.bind(0, index, session.buffer(len(words), words)) == 0, item.name
    pointers = []
    for index, want in enumerate(expected):
        pointers.append(session.buffer(want.size))
        assert session.bind(1, index, pointers[-1]) == 0, index
    assert session.run() == 0
    saved = [
        session.save(pointer, want.size, f"output{index}")
        for index, (pointer, want) in enumerate(zip(pointers, expected))
    ]
    session.execute()
    absolute, relative = tolerance
    worst = 0.0
    for index, (want, path) in enumerate(zip(expected, saved)):
        got = np.frombuffer(path.read_bytes(), np.float32).reshape(want.shape)
        assert np.isfinite(got).all(), (name, index)
        error = np.abs(got - want)
        bound = absolute + relative * np.abs(want)
        assert (error <= bound).all(), (name, index, float(error.max()), got.ravel()[:8], want.ravel()[:8])
        worst = max(worst, float(error.max()))
    print(f"{name}: {len(expected)} outputs match ONNX Runtime, worst error {worst:.3g}")


@case
def simplified_layer_norm():
    """SimplifiedLayerNormalization over the hidden axis and per head (the
    Q/K norm of LFM2), and SkipSimplifiedLayerNormalization with input ==
    skip (the final norm, RMSNorm(2x))."""
    rng = np.random.default_rng(0x51)
    hidden = rng.standard_normal((1, 1, 2048), np.float32) * 3
    weight = rng.standard_normal(2048).astype(np.float32)
    head_weight = rng.standard_normal(64).astype(np.float32)
    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["x", "w"], ["normed"], epsilon=1e-5),
        helper.make_node("Reshape", ["normed", "head_shape"], ["heads"]),
        helper.make_node("SimplifiedLayerNormalization", ["heads", "hw"], ["head_normed"], epsilon=1e-5),
        helper.make_node("Reshape", ["head_normed", "flat_shape"], ["flat"]),
        helper.make_node(
            "SkipSimplifiedLayerNormalization", ["flat", "flat", "w"], ["final"], domain="com.microsoft", epsilon=1e-5
        ),
    ]
    model = save_model(
        "simplified_layer_norm",
        nodes,
        [value("x", TensorProto.FLOAT, [1, 1, 2048])],
        [value("normed", TensorProto.FLOAT, [1, 1, 2048]), value("final", TensorProto.FLOAT, [1, 1, 2048])],
        [
            tensor("w", weight),
            tensor("hw", head_weight),
            tensor("head_shape", np.array([1, 32, 64], np.int64)),
            tensor("flat_shape", np.array([1, 1, 2048], np.int64)),
        ],
    )
    run_case("simplified_layer_norm", model, {"x": hidden}, (1e-6, 1e-5))


@case
def split():
    """Split of the LFM2 short-convolution input projection into B, C and x:
    Transpose [1, 1, 3n] -> [1, 3n, 1], Split along axis 1, B * x, and C
    on its own."""
    rng = np.random.default_rng(0x5B)
    projected = rng.standard_normal((1, 1, 96), np.float32)
    nodes = [
        helper.make_node("Transpose", ["x"], ["columns"], perm=[0, 2, 1]),
        helper.make_node("Split", ["columns", "sizes"], ["b", "c", "h"], axis=1),
        helper.make_node("Mul", ["b", "h"], ["bx"]),
        helper.make_node("Neg", ["c"], ["negated"]),
    ]
    model = save_model(
        "split",
        nodes,
        [value("x", TensorProto.FLOAT, [1, 1, 96])],
        [value("bx", TensorProto.FLOAT, [1, 32, 1]), value("negated", TensorProto.FLOAT, [1, 32, 1])],
        [tensor("sizes", np.array([32, 32, 32], np.int64))],
    )
    run_case("split", model, {"x": projected}, (0.0, 0.0))


@case
def depthwise_conv():
    """The LFM2 short convolution over one new position: the conv state
    past_conv [1, C, 3] and B * x [1, C, 1] are concatenated, a depthwise
    Conv with kernel 3 and no pads gives two positions, and the last one is
    the output; the last 3 positions of the window are present_conv."""
    rng = np.random.default_rng(0xC0)
    channels = 64
    nodes = [
        helper.make_node("Concat", ["past_conv", "bx"], ["window"], axis=2),
        helper.make_node("Conv", ["window", "w"], ["convolved"], group=channels, kernel_shape=[3]),
        helper.make_node("Slice", ["convolved", "last", "end", "axis"], ["y"]),
        helper.make_node("Slice", ["window", "cache_start", "end", "axis"], ["present_conv"]),
    ]
    model = save_model(
        "depthwise_conv",
        nodes,
        [value("past_conv", TensorProto.FLOAT, [1, channels, 3]), value("bx", TensorProto.FLOAT, [1, channels, 1])],
        [value("y", TensorProto.FLOAT, [1, channels, 1]), value("present_conv", TensorProto.FLOAT, [1, channels, 3])],
        [
            tensor("w", rng.standard_normal((channels, 1, 3)).astype(np.float32)),
            tensor("last", np.array([-1], np.int64)),
            tensor("cache_start", np.array([-3], np.int64)),
            tensor("end", np.array([2**63 - 1], np.int64)),
            tensor("axis", np.array([2], np.int64)),
        ],
    )
    feeds = {
        "past_conv": rng.standard_normal((1, channels, 3)).astype(np.float32),
        "bx": rng.standard_normal((1, channels, 1)).astype(np.float32),
    }
    run_case("depthwise_conv", model, feeds, (1e-6, 1e-6))


@case
def rotary_embedding():
    """RotaryEmbedding of the LFM2 query (32 heads) and key (8 heads) of
    head size 64 at one position, with cos/sin caches of the model's form
    (theta 1e6)."""
    rng = np.random.default_rng(0x707)
    positions = 128
    inverse = 1.0 / (1e6 ** (np.arange(0, 64, 2, dtype=np.float64) / 64))
    angles = np.arange(positions, dtype=np.float64)[:, None] * inverse[None, :]
    nodes = [
        helper.make_node("RotaryEmbedding", ["q", "position_ids", "cos", "sin"], ["q_rot"], domain="com.microsoft"),
        helper.make_node("RotaryEmbedding", ["k", "position_ids", "cos", "sin"], ["k_rot"], domain="com.microsoft"),
    ]
    model = save_model(
        "rotary_embedding",
        nodes,
        [
            value("q", TensorProto.FLOAT, [1, 1, 2048]),
            value("k", TensorProto.FLOAT, [1, 1, 512]),
            value("position_ids", TensorProto.INT64, [1, 1]),
        ],
        [value("q_rot", TensorProto.FLOAT, [1, 1, 2048]), value("k_rot", TensorProto.FLOAT, [1, 1, 512])],
        [tensor("cos", np.cos(angles).astype(np.float32)), tensor("sin", np.sin(angles).astype(np.float32))],
    )
    feeds = {
        "q": rng.standard_normal((1, 1, 2048)).astype(np.float32),
        "k": rng.standard_normal((1, 1, 512)).astype(np.float32),
        "position_ids": np.array([[97]], np.int64),
    }
    run_case("rotary_embedding", model, feeds, (1e-6, 1e-6))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_contrib_rewrites=passed cases={len(selected or CASES)}")
