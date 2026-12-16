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
from onnx_host_interpreter import static_tensor_words  # noqa: E402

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
def matmul_nbits_zero_points():
    """The LFM2 lm_head: K = 2048 and N = 65536 with packed zero points."""
    rng = np.random.default_rng(0x2E)
    head, head_scales, head_zero = quantized_block_weights(rng, 65536, 2048)
    node = helper.make_node(
        "MatMulNBits", ["h", "head", "head_scales", "head_zero"], ["logits"],
        domain="com.microsoft", K=2048, N=65536, bits=4, block_size=32,
    )
    model = save_model(
        "matmul_nbits_zero_points",
        [node],
        [value("h", TensorProto.FLOAT, [1, 1, 2048])],
        [value("logits", TensorProto.FLOAT, [1, 1, 65536])],
        [
            tensor("head", head),
            tensor("head_scales", head_scales),
            tensor("head_zero", head_zero),
        ],
    )
    feeds = {"h": rng.standard_normal((1, 1, 2048)).astype(np.float32)}
    run_case("matmul_nbits_zero_points", model, feeds, (1e-4, 1e-5))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_contrib_rewrites=passed cases={len(selected or CASES)}")
