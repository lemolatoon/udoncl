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


@case
def group_query_attention():
    """GroupQueryAttention of the LFM2 shape (32 query heads, 8 key/value
    heads, head size 64, scale 1/8) for one new position, with seqlens_k and
    total_sequence_length computed from an all-ones attention mask as the
    ONNX Runtime GenAI export does. The past is bounded at 8 positions with
    total_sequence_length = past_sequence_length + 1; the run covers pasts
    of 0, 3 and 8 positions, bound densely."""
    rng = np.random.default_rng(0x6A)
    heads, kv_heads, head = 32, 8, 64
    bound = 8
    nodes = [
        helper.make_node("ReduceSum", ["attention_mask", "one"], ["count"], keepdims=0),
        helper.make_node("Sub", ["count", "one"], ["last"]),
        helper.make_node("Cast", ["last"], ["seqlens_k"], to=TensorProto.INT32),
        helper.make_node("Shape", ["attention_mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "index"], ["extent"], axis=0),
        helper.make_node("Cast", ["extent"], ["total"], to=TensorProto.INT32),
        helper.make_node(
            "GroupQueryAttention",
            ["q", "k", "v", "past_key", "past_value", "seqlens_k", "total", "", ""],
            ["attention", "present_key", "present_value"],
            domain="com.microsoft",
            num_heads=heads,
            kv_num_heads=kv_heads,
            scale=0.125,
            do_rotary=0,
            local_window_size=-1,
            softcap=0.0,
        ),
    ]
    # Every input and output names the batch dimension: the ONNX-MLIR
    # importer drops the onnx.dim_params entry of an output without symbolic
    # dimensions and shifts the later ones onto the wrong outputs.
    model = save_model(
        "group_query_attention",
        nodes,
        [
            value("q", TensorProto.FLOAT, ["batch_size", 1, heads * head]),
            value("k", TensorProto.FLOAT, ["batch_size", 1, kv_heads * head]),
            value("v", TensorProto.FLOAT, ["batch_size", 1, kv_heads * head]),
            value("attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]),
            value("past_key", TensorProto.FLOAT, ["batch_size", kv_heads, "past_sequence_length", head]),
            value("past_value", TensorProto.FLOAT, ["batch_size", kv_heads, "past_sequence_length", head]),
        ],
        [
            value("attention", TensorProto.FLOAT, ["batch_size", 1, heads * head]),
            value("present_key", TensorProto.FLOAT, ["batch_size", kv_heads, "total_sequence_length", head]),
            value("present_value", TensorProto.FLOAT, ["batch_size", kv_heads, "total_sequence_length", head]),
        ],
        [tensor("one", np.array([1], np.int64)), tensor("index", np.array(1, np.int64))],
    )
    reference = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    host, kernels, partial = harness.compile_library(
        model,
        "group_query_attention",
        [
            "--dimension",
            "batch_size=1",
            "--dimension-bound",
            f"past_sequence_length={bound}",
            "--dimension-alias",
            "total_sequence_length=past_sequence_length+1",
        ],
    )
    # The presents are in-place Concats of the pasts.
    assert partial, "no partial-output kernel for the presents"
    session = Session(harness, "group_query_attention", host, kernels)
    checks = []
    for past in (0, 3, bound):
        feeds = {
            "q": rng.standard_normal((1, 1, heads * head)).astype(np.float32),
            "k": rng.standard_normal((1, 1, kv_heads * head)).astype(np.float32),
            "v": rng.standard_normal((1, 1, kv_heads * head)).astype(np.float32),
            "attention_mask": np.ones((1, past + 1), np.int64),
            "past_key": rng.standard_normal((1, kv_heads, past, head)).astype(np.float32),
            "past_value": rng.standard_normal((1, kv_heads, past, head)).astype(np.float32),
        }
        expected = reference.run(None, feeds)
        statuses = []
        for index, name in enumerate(["q", "k", "v", "attention_mask", "past_key", "past_value"]):
            words = words_of(feeds[name])
            pointer = session.buffer(max(len(words), 1), words)
            if name == "attention_mask":
                statuses.append(session.bind(0, index, pointer, past + 1, past + 1))
            elif name.startswith("past"):
                statuses.append(session.bind(0, index, pointer, past, past))
            else:
                statuses.append(session.bind(0, index, pointer))
        outputs = [session.buffer(want.size) for want in expected]
        statuses.append(session.bind(1, 0, outputs[0]))
        statuses.append(session.bind(1, 1, outputs[1], past + 1, past + 1))
        statuses.append(session.bind(1, 2, outputs[2], past + 1, past + 1))
        assert statuses == [0] * 9, statuses
        assert session.run() == 0
        saved = [session.save(pointer, want.size, f"t{past}-output{index}") for index, (pointer, want) in enumerate(zip(outputs, expected))]
        checks.append((past, expected, saved))
    session.execute()
    worst = 0.0
    for past, expected, saved in checks:
        for index, (want, path) in enumerate(zip(expected, saved)):
            got = np.frombuffer(path.read_bytes(), np.float32).reshape(want.shape)
            if index:
                # The presents are copies of the past and the new key/value.
                assert np.array_equal(got, want), (past, index)
                continue
            error = float(np.abs(got - want).max())
            worst = max(worst, error)
            assert error <= 1e-5, (past, error)
    print(f"group_query_attention: pasts 0, 3, {bound} match ONNX Runtime, presents exact, worst attention error {worst:.3g}")


def quantized_block_weights(rng, n, k):
    """Random ORT MatMulNBits/GatherBlockQuantized operands: packed 4-bit
    weights [n, blocks, 16] (low nibble first), scales [n, blocks] and
    packed uint8 zero points [n, ceil(blocks / 2)]."""
    blocks = (k + 31) // 32
    packed = rng.integers(0, 256, (n, blocks, 16), dtype=np.uint8)
    scales = (rng.random((n, blocks), dtype=np.float32) * 0.04 + 0.005).astype(np.float32)
    zero_points = rng.integers(0, 256, (n, (blocks + 1) // 2), dtype=np.uint8)
    return packed, scales, zero_points


@case
def matmul_nbits():
    """com.microsoft::MatMulNBits at the Device limits of the LFM2 graph:
    the MLP down projection depth K = 8192 and the lm_head width N = 65536,
    in float (accuracy_level 0)."""
    rng = np.random.default_rng(0x94)
    deep_k, deep_n, wide_k, wide_n = 8192, 64, 64, 65536
    deep, deep_scales, _ = quantized_block_weights(rng, deep_n, deep_k)
    wide, wide_scales, _ = quantized_block_weights(rng, wide_n, wide_k)
    nodes = [
        helper.make_node("MatMulNBits", ["x", "deep", "deep_scales"], ["y"], domain="com.microsoft",
                         K=deep_k, N=deep_n, bits=4, block_size=32),
        helper.make_node("MatMulNBits", ["h", "wide", "wide_scales"], ["logits"], domain="com.microsoft",
                         K=wide_k, N=wide_n, bits=4, block_size=32),
    ]
    model = save_model(
        "matmul_nbits",
        nodes,
        [value("x", TensorProto.FLOAT, [1, 1, deep_k]), value("h", TensorProto.FLOAT, [1, 1, wide_k])],
        [value("y", TensorProto.FLOAT, [1, 1, deep_n]), value("logits", TensorProto.FLOAT, [1, 1, wide_n])],
        [
            tensor("deep", deep),
            tensor("deep_scales", deep_scales),
            tensor("wide", wide),
            tensor("wide_scales", wide_scales),
        ],
    )
    feeds = {
        "x": rng.standard_normal((1, 1, deep_k)).astype(np.float32),
        "h": rng.standard_normal((1, 1, wide_k)).astype(np.float32),
    }
    # Outputs are sums of up to 8192 terms of order 0.1; 1e-5 relative
    # plus 1e-4 absolute is a few hundred ulps of their magnitude.
    run_case("matmul_nbits", model, feeds, (1e-4, 1e-5))


@case
def matmul_nbits_zero_points():
    """The LFM2 lm_head: MatMulNBits K = 2048, N = 65536 with explicit packed
    uint8 zero points (two per byte, even block in the low nibble), in
    float; and an odd block count (K = 96, three blocks), whose last zero
    point byte is half used."""
    rng = np.random.default_rng(0x2E)
    head, head_scales, head_zero = quantized_block_weights(rng, 65536, 2048)
    odd, odd_scales, odd_zero = quantized_block_weights(rng, 40, 96)
    nodes = [
        helper.make_node("MatMulNBits", ["h", "head", "head_scales", "head_zero"], ["logits"],
                         domain="com.microsoft", K=2048, N=65536, bits=4, block_size=32),
        helper.make_node("MatMulNBits", ["x", "odd", "odd_scales", "odd_zero"], ["y"],
                         domain="com.microsoft", K=96, N=40, bits=4, block_size=32),
    ]
    model = save_model(
        "matmul_nbits_zero_points",
        nodes,
        [value("h", TensorProto.FLOAT, [1, 1, 2048]), value("x", TensorProto.FLOAT, [1, 1, 96])],
        [value("logits", TensorProto.FLOAT, [1, 1, 65536]), value("y", TensorProto.FLOAT, [1, 1, 40])],
        [
            tensor("head", head),
            tensor("head_scales", head_scales),
            tensor("head_zero", head_zero),
            tensor("odd", odd),
            tensor("odd_scales", odd_scales),
            tensor("odd_zero", odd_zero),
        ],
    )
    feeds = {
        "h": rng.standard_normal((1, 1, 2048)).astype(np.float32),
        "x": rng.standard_normal((1, 1, 96)).astype(np.float32),
    }
    run_case("matmul_nbits_zero_points", model, feeds, (1e-4, 1e-5))


@case
def gather_block_quantized():
    """The LFM2 embedding: com.microsoft::GatherBlockQuantized of uint8
    data [V, H / 2] (two 4-bit values per byte, low nibble first), scales
    [V, H / 32] and packed uint8 zero points [V, H / 64], gather_axis 0,
    quantize_axis 1, at token ids 0, V - 1, a negative id and one in
    between, then an RmsNorm as in the model."""
    rng = np.random.default_rng(0x6B)
    vocab, hidden = 4096, 2048
    data, scales, zero_points = quantized_block_weights(rng, vocab, hidden)
    nodes = [
        helper.make_node("GatherBlockQuantized", ["data", "input_ids", "scales", "zero_points"], ["embedded"],
                         domain="com.microsoft", bits=4, block_size=32, gather_axis=0, quantize_axis=1),
        helper.make_node("SimplifiedLayerNormalization", ["embedded", "w"], ["normed"], epsilon=1e-5),
    ]
    model = save_model(
        "gather_block_quantized",
        nodes,
        [value("input_ids", TensorProto.INT64, [1, 4])],
        [value("embedded", TensorProto.FLOAT, [1, 4, hidden]), value("normed", TensorProto.FLOAT, [1, 4, hidden])],
        [
            tensor("data", data.reshape(vocab, hidden // 2)),
            tensor("scales", scales),
            tensor("zero_points", zero_points),
            tensor("w", rng.standard_normal(hidden).astype(np.float32)),
        ],
    )
    feeds = {"input_ids": np.array([[0, vocab - 1, -3, 1234]], np.int64)}
    # The dequantized embedding is exact: (q - zero point) * scale is one
    # rounding of exactly representable operands.
    run_case("gather_block_quantized", model, feeds, (1e-6, 1e-5))


@case
def tied_embedding():
    """A tied q4 embedding as LFM2 exports it: the GatherBlockQuantized
    table [V, H / 2] and the lm_head MatMulNBits weight [V, H / 32, 16] are
    separate initializers with the same bytes, sharing the scales and zero
    points; a float initializer and its copy of the same type scale the
    embedding. Both operators read one stored table: the static data
    directory holds one file per distinct payload, numbered from zero like
    the module's static tensor records."""
    rng = np.random.default_rng(0x71ED)
    vocab, hidden = 2048, 128
    packed, scales, zero_points = quantized_block_weights(rng, vocab, hidden)
    gamma = rng.standard_normal(hidden).astype(np.float32)
    bias = rng.standard_normal(vocab).astype(np.float32)
    nodes = [
        helper.make_node("GatherBlockQuantized", ["table", "input_ids", "scales", "zero_points"], ["embedded"],
                         domain="com.microsoft", bits=4, block_size=32, gather_axis=0, quantize_axis=1),
        helper.make_node("Mul", ["embedded", "gamma"], ["scaled"]),
        helper.make_node("Mul", ["embedded", "gamma_copy"], ["copied"]),
        helper.make_node("MatMulNBits", ["scaled", "head", "scales", "zero_points"], ["projected"],
                         domain="com.microsoft", K=hidden, N=vocab, bits=4, block_size=32),
        helper.make_node("Add", ["projected", "bias"], ["logits"]),
    ]
    model = save_model(
        "tied_embedding",
        nodes,
        [value("input_ids", TensorProto.INT64, [1, 1])],
        [
            value("embedded", TensorProto.FLOAT, [1, 1, hidden]),
            value("copied", TensorProto.FLOAT, [1, 1, hidden]),
            value("logits", TensorProto.FLOAT, [1, 1, vocab]),
        ],
        [
            tensor("table", packed.reshape(vocab, hidden // 2)),
            tensor("scales", scales),
            tensor("zero_points", zero_points),
            tensor("gamma", gamma),
            tensor("gamma_copy", gamma.copy()),
            tensor("head", packed),
            # A payload of its own after the shared ones: its file moves to
            # the next free id.
            tensor("bias", bias),
        ],
    )
    # The logits sum 128 dequantized products; the rest is exact.
    run_case("tied_embedding", model, {"input_ids": np.array([[1234]], np.int64)}, (1e-5, 1e-5))

    static = output / "tied_embedding-static"
    files = {int(path.stem.removeprefix("tensor_")): path.read_bytes() for path in static.glob("tensor_*.bytes")}
    assert sorted(files) == list(range(len(files))), sorted(files)
    payloads = list(files.values())
    assert len(set(payloads)) == len(payloads), "a payload is stored twice"
    for array in (packed, scales, zero_points, gamma, bias):
        assert payloads.count(array.tobytes()) == 1, array.shape
    records = static_tensor_words((output / "tied_embedding.generic.mlir").read_text(encoding="utf-8"))
    assert sorted(records) == sorted(files), (sorted(records), sorted(files))
    print(f"tied_embedding: {len(files)} static payloads for 7 initializers")


@case
def gated_mlp():
    """The LFM2 MLP: gate and up MatMulNBits of one activation (merged into
    one node of 16384 columns), SiLU(gate) * up in one synthesized kernel
    that reads both halves of the merged result, and the down projection.
    The synthesized kernel reads an input twice as long as the surface it
    writes."""
    rng = np.random.default_rng(0x3F)
    hidden, inner = 256, 8192
    gate, gate_scales, _ = quantized_block_weights(rng, inner, hidden)
    up, up_scales, _ = quantized_block_weights(rng, inner, hidden)
    down, down_scales, _ = quantized_block_weights(rng, hidden, inner)
    nodes = [
        helper.make_node("MatMulNBits", ["x", "gate", "gate_scales"], ["g"], domain="com.microsoft",
                         K=hidden, N=inner, bits=4, block_size=32),
        helper.make_node("MatMulNBits", ["x", "up", "up_scales"], ["u"], domain="com.microsoft",
                         K=hidden, N=inner, bits=4, block_size=32),
        helper.make_node("Sigmoid", ["g"], ["s"]),
        helper.make_node("Mul", ["g", "s"], ["silu"]),
        helper.make_node("Mul", ["silu", "u"], ["h"]),
        helper.make_node("MatMulNBits", ["h", "down", "down_scales"], ["y"], domain="com.microsoft",
                         K=inner, N=hidden, bits=4, block_size=32),
    ]
    model = save_model(
        "gated_mlp",
        nodes,
        [value("x", TensorProto.FLOAT, [1, 1, hidden])],
        [value("h", TensorProto.FLOAT, [1, 1, inner]), value("y", TensorProto.FLOAT, [1, 1, hidden])],
        [
            tensor("gate", gate),
            tensor("gate_scales", gate_scales),
            tensor("up", up),
            tensor("up_scales", up_scales),
            tensor("down", down),
            tensor("down_scales", down_scales),
        ],
    )
    run_case("gated_mlp", model, {"x": rng.standard_normal((1, 1, hidden)).astype(np.float32)}, (1e-4, 1e-4))


for name in selected or CASES:
    CASES[name]()
print(f"onnx_contrib_rewrites=passed cases={len(selected or CASES)}")
