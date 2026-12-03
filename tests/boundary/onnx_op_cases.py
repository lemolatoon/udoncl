"""Small generic ONNX operator graphs and their ONNX Runtime references.

usage: onnx_op_cases.py --self-test OUTPUT

An operator test builds a case here instead of writing its own protobuf
plumbing: one operator (or a few) with seeded random inputs and constant
initializers, built with the onnx package only, checked by onnx.checker
after strict shape inference, and run by ONNX Runtime's CPU provider for
its reference outputs. run_native() then compiles the case through the
ONNX Host pipeline and compares the outputs UdonCL computes natively
(onnx_native_harness.py) with that reference.

The builders cover the operators of convolutional and transformer
decoders: Conv (bias, stride, padding, dilation, groups), Resize (nearest),
InstanceNormalization, LayerNormalization, Erf, Div, Gemm and
DequantizeLinear (int8 per axis, int4 blockwise) feeding a MatMul. Each
takes the shapes and attributes of the case, so a test chooses small and
large variants itself; nothing here is specific to a model.

--self-test builds every builder's variants, checks the model, and
compares ONNX Runtime with an independent NumPy evaluation of the ONNX
definition, so a builder that builds the wrong graph fails here rather
than in an operator test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


@dataclass
class OpCase:
    """A checked ONNX model, its input feeds and the tolerance an
    implementation must meet: |got - want| <= absolute + relative * |want|."""

    name: str
    model: onnx.ModelProto
    feeds: dict[str, np.ndarray]
    tolerance: tuple[float, float] = (1e-5, 1e-5)
    _reference: list[np.ndarray] | None = field(default=None, repr=False)

    def save(self, directory) -> Path:
        path = Path(directory) / f"{self.name}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(self.model, path)
        return path

    def reference(self) -> list[np.ndarray]:
        """ONNX Runtime's CPU outputs, in graph output order. Graph
        optimizations are off: they may replace the ONNX operators with
        approximations (DequantizeLinear -> MatMul becomes MatMulNBits,
        which quantizes the activation to int8 by default)."""
        if self._reference is None:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            session = ort.InferenceSession(
                self.model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            self._reference = session.run(None, self.feeds)
        return self._reference


def make_case(
    name,
    nodes,
    inputs,
    outputs,
    initializers=None,
    *,
    opset=17,
    tolerance=(1e-5, 1e-5),
):
    """A case of `nodes`. `inputs` maps graph input names to their feeds,
    `outputs` names the float graph outputs (their shapes come from shape
    inference), and `initializers` maps names to arrays or TensorProtos
    (for element types NumPy lacks, such as INT4)."""
    tensors = []
    for key, value in (initializers or {}).items():
        tensors.append(value if isinstance(value, TensorProto) else numpy_helper.from_array(np.asarray(value), key))
    graph = helper.make_graph(
        nodes,
        name,
        [
            helper.make_tensor_value_info(key, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape)
            for key, value in inputs.items()
        ],
        [helper.make_tensor_value_info(key, TensorProto.FLOAT, None) for key in outputs],
        tensors,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    # INT4 and blocked DequantizeLinear need opset 21 and IR 10.
    model.ir_version = 10 if opset >= 21 else 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    # Give every output its inferred type, so consumers see a typed graph.
    inferred = {info.name: info for info in model.graph.value_info}
    for output in model.graph.output:
        if output.name in inferred:
            output.CopyFrom(inferred[output.name])
    onnx.checker.check_model(model, full_check=True)
    return OpCase(name, model, dict(inputs), tolerance)


def _normal(rng, shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def conv(
    rng,
    input_shape,
    out_channels,
    kernel,
    *,
    strides=(1, 1),
    pads=(0, 0, 0, 0),
    dilations=(1, 1),
    group=1,
    bias=True,
    auto_pad=None,
    name="conv",
):
    """Conv(x, w[, b]) of an NCHW input and a constant filter (and bias)."""
    channels = input_shape[1]
    weight = _normal(rng, (out_channels, channels // group, *kernel), 1.0 / math.sqrt(channels * kernel[0] * kernel[1]))
    initializers = {"w": weight}
    if bias:
        initializers["b"] = _normal(rng, (out_channels,))
    attributes = {"kernel_shape": list(kernel), "strides": list(strides), "dilations": list(dilations), "group": group}
    if auto_pad is None:
        attributes["pads"] = list(pads)
    else:
        attributes["auto_pad"] = auto_pad
    node = helper.make_node("Conv", ["x", "w", "b"] if bias else ["x", "w"], ["y"], **attributes)
    return make_case(name, [node], {"x": _normal(rng, input_shape)}, ["y"], initializers, tolerance=(1e-5, 1e-4))


def resize_nearest(
    rng,
    input_shape,
    scales,
    *,
    coordinate_transformation_mode="asymmetric",
    nearest_mode="floor",
    opset=17,
    name="resize_nearest",
):
    """Resize(x, roi="", scales) with mode nearest."""
    node = helper.make_node(
        "Resize",
        ["x", "", "scales"],
        ["y"],
        mode="nearest",
        coordinate_transformation_mode=coordinate_transformation_mode,
        nearest_mode=nearest_mode,
    )
    return make_case(
        name,
        [node],
        {"x": _normal(rng, input_shape)},
        ["y"],
        {"scales": np.asarray(scales, np.float32)},
        opset=opset,
        tolerance=(0.0, 0.0),
    )


def instance_normalization(rng, input_shape, *, epsilon=1e-5, name="instance_normalization"):
    """InstanceNormalization(x, scale, bias) over the spatial axes."""
    channels = input_shape[1]
    node = helper.make_node("InstanceNormalization", ["x", "scale", "bias"], ["y"], epsilon=epsilon)
    return make_case(
        name,
        [node],
        {"x": _normal(rng, input_shape, 2.0) + 0.5},
        ["y"],
        {"scale": _normal(rng, (channels,)), "bias": _normal(rng, (channels,))},
        tolerance=(1e-5, 1e-4),
    )


def layer_normalization(rng, input_shape, *, axis=-1, epsilon=1e-5, name="layer_normalization"):
    """LayerNormalization(x, scale, bias) over the axes from `axis` on."""
    normalized = tuple(input_shape[axis:])
    node = helper.make_node("LayerNormalization", ["x", "scale", "bias"], ["y"], axis=axis, epsilon=epsilon)
    return make_case(
        name,
        [node],
        {"x": _normal(rng, input_shape, 2.0) + 0.5},
        ["y"],
        {"scale": _normal(rng, normalized), "bias": _normal(rng, normalized)},
        tolerance=(1e-5, 1e-4),
    )


def erf(rng, shape, *, name="erf"):
    """Erf(x) over [-4, 4], where it saturates."""
    x = rng.uniform(-4.0, 4.0, shape).astype(np.float32)
    return make_case(name, [helper.make_node("Erf", ["x"], ["y"])], {"x": x}, ["y"], tolerance=(1e-6, 1e-6))


def div(rng, shape, divisor_shape, *, constant_divisor=True, name="div"):
    """Div(x, d) with NumPy broadcasting; `d` is an initializer or a
    second input, bounded away from zero."""
    divisor = (rng.uniform(0.5, 2.0, divisor_shape) * rng.choice([-1.0, 1.0], divisor_shape)).astype(np.float32)
    node = helper.make_node("Div", ["x", "d"], ["y"])
    inputs = {"x": _normal(rng, shape)}
    initializers = {}
    if constant_divisor:
        initializers["d"] = divisor
    else:
        inputs["d"] = divisor
    return make_case(name, [node], inputs, ["y"], initializers, tolerance=(0.0, 1e-6))


def gemm(rng, m, k, n, *, trans_a=0, trans_b=1, alpha=1.0, beta=1.0, bias_shape=None, name="gemm"):
    """Gemm(a, b[, c]) with a constant b (and c); b is [n, k] for trans_b."""
    a = _normal(rng, (k, m) if trans_a else (m, k))
    initializers = {"b": _normal(rng, (n, k) if trans_b else (k, n), 1.0 / math.sqrt(k))}
    inputs = ["a", "b"]
    if bias_shape is not None:
        initializers["c"] = _normal(rng, bias_shape)
        inputs.append("c")
    node = helper.make_node("Gemm", inputs, ["y"], transA=trans_a, transB=trans_b, alpha=alpha, beta=beta)
    return make_case(name, [node], {"a": a}, ["y"], initializers, tolerance=(1e-5, 1e-4))


def dequantize_matmul(rng, m, k, n, *, bits=8, axis=1, block_size=0, zero_point=False, name="dequantize_matmul"):
    """MatMul(x, DequantizeLinear(q, scale[, zero_point])) with a constant
    [k, n] weight: int8 with one scale per index of `axis`, or blockwise
    with `block_size` consecutive elements of `axis` sharing a scale
    (int4 needs a block size). Opset 21."""
    low, high = (-128, 127) if bits == 8 else (-8, 7)
    quantized = rng.integers(low, high + 1, (k, n)).astype(np.int8)
    scale_shape = [k, n]
    if block_size:
        scale_shape[axis] = -(-scale_shape[axis] // block_size)
    else:
        scale_shape = [(k, n)[axis]]
    scale = rng.uniform(0.005, 0.02, scale_shape).astype(np.float32)
    element = TensorProto.INT8 if bits == 8 else TensorProto.INT4
    initializers = {
        "q": helper.make_tensor("q", element, [k, n], quantized.ravel().tolist()),
        "scale": scale,
    }
    inputs = ["q", "scale"]
    if zero_point:
        zero = rng.integers(low // 2, high // 2 + 1, scale_shape).astype(np.int8)
        initializers["zero_point"] = helper.make_tensor("zero_point", element, list(zero.shape), zero.ravel().tolist())
        inputs.append("zero_point")
    attributes = {"axis": axis}
    if block_size:
        attributes["block_size"] = block_size
    nodes = [
        helper.make_node("DequantizeLinear", inputs, ["w"], **attributes),
        helper.make_node("MatMul", ["x", "w"], ["y"]),
    ]
    return make_case(name, nodes, {"x": _normal(rng, (m, k))}, ["y"], initializers, opset=21, tolerance=(1e-5, 1e-4))


def words_of(array):
    """The Device words of a tensor: float32 bit patterns, int64 as two,
    int32 as its bits."""
    array = np.ascontiguousarray(array)
    if array.dtype == np.int64:
        return list(struct.unpack(f"<{array.size * 2}I", array.tobytes()))
    if array.dtype == np.int32:
        return list(struct.unpack(f"<{array.size}I", array.tobytes()))
    return list(struct.unpack(f"<{array.size}I", array.astype(np.float32).tobytes()))


def run_native(harness, case, directory, arguments=()):
    """Compiles `case` through the ONNX Host pipeline, runs it once on the
    native renderer and the CPU builds of the library kernels, and checks
    every float output against ONNX Runtime within the case's tolerance.
    Returns the worst absolute error."""
    from onnx_native_harness import Session

    expected = case.reference()
    model = case.save(directory)
    host, kernels, _ = harness.compile_library(model, case.name, list(arguments))
    session = Session(harness, case.name, host, kernels)
    for index, item in enumerate(case.model.graph.input):
        words = words_of(case.feeds[item.name])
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
    absolute, relative = case.tolerance
    worst = 0.0
    for index, (want, path) in enumerate(zip(expected, saved)):
        got = np.frombuffer(path.read_bytes(), np.float32).reshape(want.shape)
        assert np.isfinite(got).all(), (case.name, index)
        error = np.abs(got - want)
        assert (error <= absolute + relative * np.abs(want)).all(), (case.name, index, float(error.max()))
        worst = max(worst, float(error.max()))
    return worst


# NumPy evaluations of the ONNX definitions, for the self-test only.


def _conv_reference(x, w, b, strides, pads, dilations, group):
    batches, channels, height, width = x.shape
    out_channels, group_channels, kernel_h, kernel_w = w.shape
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    out_h = (height + pads[0] + pads[2] - dilations[0] * (kernel_h - 1) - 1) // strides[0] + 1
    out_w = (width + pads[1] + pads[3] - dilations[1] * (kernel_w - 1) - 1) // strides[1] + 1
    y = np.zeros((batches, out_channels, out_h, out_w))
    per_group = out_channels // group
    for oc in range(out_channels):
        first = (oc // per_group) * group_channels
        for i in range(kernel_h):
            for j in range(kernel_w):
                rows = padded[:, first : first + group_channels, i * dilations[0] :, j * dilations[1] :]
                window = rows[:, :, : out_h * strides[0] : strides[0], : out_w * strides[1] : strides[1]]
                y[:, oc] += np.einsum("nchw,c->nhw", window, w[oc, :, i, j])
        if b is not None:
            y[:, oc] += b[oc]
    return y


def _self_test(output):
    rng = np.random.default_rng(0x0D)
    checks = []

    def check(case, want, tolerance=None):
        model = case.save(output)
        onnx.checker.check_model(str(model), full_check=True)
        (got,) = case.reference()
        absolute, relative = tolerance or case.tolerance
        assert got.shape == want.shape, (case.name, got.shape, want.shape)
        error = np.abs(got.astype(np.float64) - want)
        assert (error <= absolute + relative * np.abs(want)).all(), (case.name, float(error.max()))
        checks.append(case.name)

    for name, kwargs in {
        "conv_bias_pad": dict(input_shape=(1, 3, 7, 6), out_channels=4, kernel=(3, 3), pads=(1, 1, 1, 1)),
        "conv_stride_asymmetric": dict(
            input_shape=(2, 4, 9, 8), out_channels=5, kernel=(3, 2), strides=(2, 1), pads=(1, 0, 0, 1)
        ),
        "conv_dilated_no_bias": dict(input_shape=(1, 2, 8, 8), out_channels=3, kernel=(3, 3), dilations=(2, 1), bias=False),
        "conv_grouped": dict(input_shape=(1, 6, 5, 5), out_channels=4, kernel=(1, 1), group=2),
        "conv_large_channels": dict(input_shape=(1, 64, 4, 4), out_channels=8, kernel=(3, 3), pads=(1, 1, 1, 1)),
    }.items():
        case = conv(rng, name=name, **kwargs)
        initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in case.model.graph.initializer}
        want = _conv_reference(
            case.feeds["x"],
            initializers["w"],
            initializers.get("b"),
            kwargs.get("strides", (1, 1)),
            kwargs.get("pads", (0, 0, 0, 0)),
            kwargs.get("dilations", (1, 1)),
            kwargs.get("group", 1),
        )
        check(case, want, (1e-5, 1e-4))

    for name, scales, opset in (("resize_x2", (1, 1, 2, 2), 17), ("resize_x3_opset19", (1, 1, 3, 3), 19)):
        case = resize_nearest(rng, (1, 2, 3, 4), scales, opset=opset, name=name)
        x = case.feeds["x"]
        rows = np.floor(np.arange(x.shape[2] * scales[2]) / scales[2]).astype(int)
        columns = np.floor(np.arange(x.shape[3] * scales[3]) / scales[3]).astype(int)
        check(case, x[:, :, rows][:, :, :, columns].astype(np.float64))

    case = instance_normalization(rng, (2, 3, 5, 4), epsilon=1e-6)
    initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in case.model.graph.initializer}
    x = case.feeds["x"].astype(np.float64)
    mean = x.mean(axis=(2, 3), keepdims=True)
    variance = x.var(axis=(2, 3), keepdims=True)
    normalized = (x - mean) / np.sqrt(variance + 1e-6)
    check(case, normalized * initializers["scale"][:, None, None] + initializers["bias"][:, None, None])

    for name, shape, axis in (("layer_norm_last", (2, 5, 16), -1), ("layer_norm_two_axes", (2, 3, 4, 8), 2)):
        case = layer_normalization(rng, shape, axis=axis, name=name)
        initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in case.model.graph.initializer}
        x = case.feeds["x"].astype(np.float64)
        axes = tuple(range(axis % len(shape), len(shape)))
        normalized = (x - x.mean(axis=axes, keepdims=True)) / np.sqrt(x.var(axis=axes, keepdims=True) + 1e-5)
        check(case, normalized * initializers["scale"] + initializers["bias"])

    case = erf(rng, (3, 7))
    check(case, np.vectorize(math.erf)(case.feeds["x"].astype(np.float64)))

    for name, shapes, constant in (("div_scalar", ((2, 3, 4), ()), True), ("div_broadcast_input", ((2, 3, 4), (3, 1)), False)):
        case = div(rng, *shapes, constant_divisor=constant, name=name)
        divisor = case.feeds["d"] if not constant else numpy_helper.to_array(case.model.graph.initializer[0])
        check(case, case.feeds["x"].astype(np.float64) / divisor)

    for name, kwargs in {
        "gemm_trans_b_bias": dict(m=2, k=16, n=8, bias_shape=(8,)),
        "gemm_trans_a_scaled": dict(m=3, k=5, n=4, trans_a=1, trans_b=0, alpha=0.5, beta=2.0, bias_shape=(3, 1)),
    }.items():
        case = gemm(rng, name=name, **kwargs)
        initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in case.model.graph.initializer}
        a = case.feeds["a"].astype(np.float64)
        b = initializers["b"].astype(np.float64)
        a = a.T if kwargs.get("trans_a") else a
        b = b.T if kwargs.get("trans_b", 1) else b
        want = kwargs.get("alpha", 1.0) * a @ b + kwargs.get("beta", 1.0) * initializers["c"]
        check(case, want)

    for name, kwargs in {
        "dq_int8_per_axis": dict(m=2, k=16, n=8, bits=8, axis=1),
        "dq_int8_zero_point": dict(m=2, k=16, n=8, bits=8, axis=0, zero_point=True),
        "dq_int4_block32": dict(m=2, k=64, n=8, bits=4, axis=0, block_size=32),
    }.items():
        case = dequantize_matmul(rng, name=name, **kwargs)
        initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in case.model.graph.initializer}
        q = initializers["q"].astype(np.float64)
        zero = initializers.get("zero_point", np.zeros(1)).astype(np.float64)
        scale = initializers["scale"].astype(np.float64)
        axis, block = kwargs["axis"], kwargs.get("block_size", 0)
        if block:
            scale = np.repeat(scale, block, axis=axis)
            zero = np.repeat(zero, block, axis=axis) if zero.ndim == 2 else zero
        elif axis == 0:
            scale, zero = scale[:, None], (zero[:, None] if zero.size > 1 else zero)
        weight = (q - zero) * scale
        check(case, case.feeds["x"].astype(np.float64) @ weight)

    # A seed fixes the case: the same builder call gives the same bytes.
    first = conv(np.random.default_rng(5), (1, 2, 4, 4), 2, (3, 3)).model.SerializeToString()
    second = conv(np.random.default_rng(5), (1, 2, 4, 4), 2, (3, 3)).model.SerializeToString()
    assert first == second
    print(f"onnx_op_cases=passed cases={len(checks)}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--self-test":
        sys.exit(__doc__.splitlines()[2])
    _self_test(Path(sys.argv[2]).resolve())
