"""Write the Stable Diffusion 1.5 VAE decoder as an ONNX model.

usage: generate_vae_onnx.py WEIGHTS.safetensors -o MODEL.onnx
           [--latent-side 64] [--weight-type int8|float32]
           [--latent-header LATENT.h] [--latent-raw LATENT.bin]

The graph is the decode path of diffusers' AutoencoderKL for the SD 1.5
configuration: post_quant_conv, then the Decoder (conv_in; a mid block of a
ResNet block, single-head self-attention and a ResNet block; four up blocks of
three ResNet blocks each, the first three followed by a nearest 2x upsampling
and a 3x3 convolution; GroupNorm, SiLU and conv_out). It reads the fp32
weights from the pinned safetensors file (scripts/fetch_sd15_vae.py) and
writes them as initializers, without torch or the onnx package
(runtime/onnx/onnx_builder.py). Its input `latent` is the latent already
divided by the scaling factor 0.18215, as diffusers passes it to
vae.decode; its output `sample` is the image in [-1, 1] (NCHW).

--weight-type int8 (the default) stores the weight of every convolution
and linear layer as int8 with one float32 scale per output channel
(symmetric, round half to even, scale = max |w| / 127) and reads it through
a DequantizeLinear (axis 0 of a convolution weight, axis 1 of a transposed
linear weight, zero point 0), as a weight-only QDQ export does; biases and
normalization weights stay float32. float32 keeps every weight.

Every operator follows PyTorch's ONNX export of these modules (opset 17):
Conv with bias, GroupNorm as Reshape -> InstanceNormalization -> Reshape ->
Mul -> Add, SiLU as x * Sigmoid(x), the attention as MatMul, a scaling Mul,
Softmax and MatMul, the upsampling as a nearest Resize with scales.

--latent-header and --latent-raw write the example's fixed latent: N(0, 1)
samples of a splitmix64 stream seeded with 0x5D15 through the Box-Muller
transform, rounded to float32, so the Host, the oracle and any other user
read the same values.
"""

from __future__ import annotations

import argparse
import array
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime/onnx"))

from onnx_builder import (  # noqa: E402
    attribute_float,
    attribute_int,
    attribute_ints,
    attribute_string,
    bytes_field,
    graph_proto,
    model_proto,
    node_proto,
    packed_ints_field,
    tensor_int64_proto,
    tensor_proto,
    value_info_proto,
    varint_field,
)

GROUPS = 32
EPSILON = 1e-6
BLOCK_OUT = (128, 256, 512, 512)
LATENT_CHANNELS = 4
LATENT_SEED = 0x5D15


def read_safetensors(path: Path):
    data = path.read_bytes()
    (length,) = struct.unpack_from("<Q", data, 0)
    header = json.loads(data[8 : 8 + length])
    header.pop("__metadata__", None)
    base = 8 + length
    tensors = {}
    for name, entry in header.items():
        if entry["dtype"] != "F32":
            raise RuntimeError(f"{name} is {entry['dtype']}, expected F32")
        start, end = entry["data_offsets"]
        tensors[name] = (tuple(entry["shape"]), data[base + start : base + end])
    return tensors


FLOAT, INT8 = 1, 3


def raw_tensor(name, shape, raw, data_type=FLOAT):
    element_bytes = 1 if data_type == INT8 else 4
    if len(raw) != element_bytes * math.prod(shape):
        raise RuntimeError(f"{name}: {len(raw)} bytes for shape {shape}")
    return packed_ints_field(1, shape) + varint_field(2, data_type) + bytes_field(8, name) + bytes_field(9, raw)


def quantized_channels(raw, channels, axis_is_first):
    """Symmetric int8 values and float32 scales of a float32 tensor with one
    scale per channel: the channels are the leading axis (axis_is_first) or
    the trailing one."""
    values = array.array("f")
    values.frombytes(raw)
    count = len(values) // channels
    if axis_is_first:
        groups = [values[index * count : (index + 1) * count] for index in range(channels)]
    else:
        groups = [values[index::channels] for index in range(channels)]
    scales = array.array("f", [max(map(abs, group)) / 127.0 for group in groups])
    quantized = [None] * channels
    for index, group in enumerate(groups):
        scale = scales[index]
        inverse = 1.0 / scale if scale else 0.0
        # round() is round half to even, as ONNX QuantizeLinear rounds.
        quantized[index] = array.array("b", [round(value * inverse) for value in group])
    if axis_is_first:
        result = array.array("b")
        for group in quantized:
            result.extend(group)
    else:
        result = array.array("b", bytes(len(values)))
        for index, group in enumerate(quantized):
            result[index::channels] = group
    return result.tobytes(), scales.tobytes()


def transposed(shape, raw):
    """A row-major [rows, columns] float32 matrix transposed."""
    rows, columns = shape
    values = array.array("f")
    values.frombytes(raw)
    out = array.array("f", bytes(len(raw)))
    for row in range(rows):
        out[row::rows] = values[row * columns : (row + 1) * columns]
    return out.tobytes()


class Decoder:
    def __init__(self, tensors, weight_type="int8"):
        self.tensors = tensors
        self.quantize = weight_type == "int8"
        self.nodes, self.initializers, self.count = [], [], 0
        self.constants = {}

    def fresh(self, stem):
        self.count += 1
        return f"{stem}_{self.count}"

    def weight(self, key):
        """An initializer of the checkpoint tensor `key`."""
        shape, raw = self.tensors[key]
        self.initializers.append(raw_tensor(key, shape, raw))
        return key

    def reshaped_weight(self, key, shape):
        _, raw = self.tensors[key]
        name = f"{key}.as_{'x'.join(map(str, shape))}"
        self.initializers.append(raw_tensor(name, shape, raw))
        return name

    def dequantized(self, name, shape, raw, axis):
        """The weight `name` of `shape` (float32 bytes `raw`), as an int8
        initializer with per-channel scales along `axis` read through a
        DequantizeLinear, or as itself."""
        if not self.quantize:
            self.initializers.append(raw_tensor(name, shape, raw))
            return name
        channels = shape[axis]
        values, scales = quantized_channels(raw, channels, axis == 0)
        self.initializers.append(raw_tensor(name + ".quantized", shape, values, INT8))
        self.initializers.append(raw_tensor(name + ".scale", [channels], scales))
        return self.op(
            "DequantizeLinear", [name + ".quantized", name + ".scale"], [attribute_int("axis", axis)]
        )

    def float_constant(self, shape, values):
        key = ("f", tuple(shape), tuple(values))
        if key not in self.constants:
            name = self.fresh("const")
            self.initializers.append(tensor_proto(name, shape, values))
            self.constants[key] = name
        return self.constants[key]

    def int_constant(self, values):
        key = ("i", tuple(values))
        if key not in self.constants:
            name = self.fresh("shape")
            self.initializers.append(tensor_int64_proto(name, [len(values)], values))
            self.constants[key] = name
        return self.constants[key]

    def op(self, kind, inputs, attributes=()):
        output = self.fresh(kind.lower())
        self.nodes.append(node_proto(kind, inputs, [output], output, attributes))
        return output

    def conv(self, x, prefix, kernel):
        pad = kernel // 2
        return self.op(
            "Conv",
            [x, self.dequantized(prefix + ".weight", *self.tensors[prefix + ".weight"], 0),
             self.weight(prefix + ".bias")],
            [
                attribute_ints("dilations", [1, 1]),
                attribute_int("group", 1),
                attribute_ints("kernel_shape", [kernel, kernel]),
                attribute_ints("pads", [pad] * 4),
                attribute_ints("strides", [1, 1]),
            ],
        )

    def group_norm(self, x, prefix, channels, height, width):
        grouped = self.op("Reshape", [x, self.int_constant([0, GROUPS, -1])])
        normalized = self.op(
            "InstanceNormalization",
            [grouped, self.float_constant([GROUPS], [1.0] * GROUPS),
             self.float_constant([GROUPS], [0.0] * GROUPS)],
            [attribute_float("epsilon", EPSILON)],
        )
        restored = self.op("Reshape", [normalized, self.int_constant([1, channels, height, width])])
        scaled = self.op("Mul", [restored, self.reshaped_weight(prefix + ".weight", [channels, 1, 1])])
        return self.op("Add", [scaled, self.reshaped_weight(prefix + ".bias", [channels, 1, 1])])

    def silu(self, x):
        return self.op("Mul", [x, self.op("Sigmoid", [x])])

    def resnet(self, x, prefix, cin, cout, height, width):
        h = self.silu(self.group_norm(x, prefix + ".norm1", cin, height, width))
        h = self.conv(h, prefix + ".conv1", 3)
        h = self.silu(self.group_norm(h, prefix + ".norm2", cout, height, width))
        h = self.conv(h, prefix + ".conv2", 3)
        shortcut = self.conv(x, prefix + ".conv_shortcut", 1) if cin != cout else x
        return self.op("Add", [shortcut, h])

    def linear(self, x, prefix):
        shape, raw = self.tensors[prefix + ".weight"]
        weight = self.dequantized(
            prefix + ".weight.transposed", [shape[1], shape[0]], transposed(shape, raw), 1
        )
        return self.op("Add", [self.op("MatMul", [x, weight]), self.weight(prefix + ".bias")])

    def attention(self, x, prefix, channels, height, width):
        h = self.group_norm(x, prefix + ".group_norm", channels, height, width)
        tokens = self.op("Reshape", [h, self.int_constant([1, channels, height * width])])
        tokens = self.op("Transpose", [tokens], [attribute_ints("perm", [0, 2, 1])])
        query = self.linear(tokens, prefix + ".query")
        key = self.linear(tokens, prefix + ".key")
        value = self.linear(tokens, prefix + ".value")
        keys = self.op("Transpose", [key], [attribute_ints("perm", [0, 2, 1])])
        scores = self.op("MatMul", [query, keys])
        scores = self.op("Mul", [scores, self.float_constant([], [1.0 / math.sqrt(channels)])])
        probabilities = self.op("Softmax", [scores], [attribute_int("axis", -1)])
        mixed = self.op("MatMul", [probabilities, value])
        mixed = self.linear(mixed, prefix + ".proj_attn")
        mixed = self.op("Transpose", [mixed], [attribute_ints("perm", [0, 2, 1])])
        mixed = self.op("Reshape", [mixed, self.int_constant([1, channels, height, width])])
        return self.op("Add", [mixed, x])

    def upsample(self, x, prefix):
        resized = self.op(
            "Resize",
            [x, "", self.float_constant([4], [1.0, 1.0, 2.0, 2.0])],
            [
                attribute_string("coordinate_transformation_mode", "asymmetric"),
                attribute_string("mode", "nearest"),
                attribute_string("nearest_mode", "floor"),
            ],
        )
        return self.conv(resized, prefix + ".conv", 3)

    def build(self, side):
        x = self.conv("latent", "post_quant_conv", 1)
        channels, size = BLOCK_OUT[-1], side
        x = self.conv(x, "decoder.conv_in", 3)
        x = self.resnet(x, "decoder.mid_block.resnets.0", channels, channels, size, size)
        x = self.attention(x, "decoder.mid_block.attentions.0", channels, size, size)
        x = self.resnet(x, "decoder.mid_block.resnets.1", channels, channels, size, size)
        for block, out in enumerate(reversed(BLOCK_OUT)):
            for index in range(3):
                x = self.resnet(
                    x, f"decoder.up_blocks.{block}.resnets.{index}",
                    channels if index == 0 else out, out, size, size,
                )
            channels = out
            if block < 3:
                x = self.upsample(x, f"decoder.up_blocks.{block}.upsamplers.0")
                size *= 2
        x = self.silu(self.group_norm(x, "decoder.conv_norm_out", channels, size, size))
        x = self.conv(x, "decoder.conv_out", 3)
        self.nodes.append(node_proto("Identity", [x], ["sample"], "sample"))
        return size


def fixed_latent(count):
    """N(0, 1) float32 samples of a splitmix64 stream (Box-Muller)."""
    state = LATENT_SEED
    mask = (1 << 64) - 1

    def uniform():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z ^= z >> 31
        return ((z >> 11) + 0.5) / float(1 << 53)

    values = []
    while len(values) < count:
        radius = math.sqrt(-2.0 * math.log(uniform()))
        angle = 2.0 * math.pi * uniform()
        values += [radius * math.cos(angle), radius * math.sin(angle)]
    return array.array("f", values[:count])


def write_latent(latent, side, header=None, raw=None):
    """Writes the latent as raw float32 words and as the Host's C header."""
    if raw:
        raw.write_bytes(latent.tobytes())
    if header:
        words = struct.unpack(f"<{len(latent)}I", latent.tobytes())
        lines = [
            "/* Generated by examples/sd/generate_vae_onnx.py: the fixed latent",
            f" * (1 x {LATENT_CHANNELS} x {side} x {side}, seed 0x{LATENT_SEED:X}) as float32 bit patterns. */",
            f"#define SD_LATENT_WORDS {len(words)}",
            "static const unsigned int sd_latent_words[SD_LATENT_WORDS] = {",
        ]
        for start in range(0, len(words), 8):
            lines.append("    " + ", ".join(f"0x{word:08x}u" for word in words[start : start + 8]) + ",")
        lines.append("};")
        header.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--latent-side", type=int, default=64)
    parser.add_argument("--weight-type", choices=("int8", "float32"), default="int8")
    parser.add_argument("--latent-header", type=Path)
    parser.add_argument("--latent-raw", type=Path)
    args = parser.parse_args()
    if args.latent_side < 1:
        parser.error("--latent-side must be positive")
    side = args.latent_side
    decoder = Decoder(read_safetensors(args.weights), args.weight_type)
    image = decoder.build(side)
    graph = graph_proto(
        "sd15_vae_decoder",
        decoder.nodes,
        decoder.initializers,
        [value_info_proto("latent", [1, LATENT_CHANNELS, side, side])],
        [value_info_proto("sample", [1, 3, image, image])],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(model_proto(graph, opset=17))
    latent = fixed_latent(LATENT_CHANNELS * side * side)
    write_latent(latent, side, args.latent_header, args.latent_raw)


if __name__ == "__main__":
    main()
