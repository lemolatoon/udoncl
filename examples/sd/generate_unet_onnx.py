"""Write the Stable Diffusion 1.5 UNet as an ONNX model.

usage: generate_unet_onnx.py WEIGHTS.safetensors -o MODEL.onnx
           [--latent-side 64] [--batch 2] [--weight-type int4|int8|float32]
           [--inputs-raw PREFIX] [--inputs-header HEADER.h]

The graph is diffusers' UNet2DConditionModel for the SD 1.5 configuration
(block widths 320, 640, 1280, 1280; 8 heads; cross-attention dimension 768;
32 groups): the sinusoidal timestep embedding and its two-layer MLP,
conv_in, three cross-attention down blocks and a down block of two ResNet
blocks each (the first three followed by a stride-2 convolution), the mid
block (ResNet, transformer, ResNet), four up blocks of three ResNet blocks
over the concatenated skips (the last three with transformers, the first
three followed by a nearest 2x upsampling and a convolution), GroupNorm,
SiLU and conv_out. A transformer is GroupNorm (eps 1e-6), a 1x1 proj_in,
LayerNorm and self-attention, LayerNorm and cross-attention over the
encoder hidden states, LayerNorm and a GEGLU feed-forward (exact GELU),
and a 1x1 proj_out, each with its residual.

It reads the fp16 weights (scripts/fetch_sd15_weights.py unet) and writes
them as float32 initializers, or with --weight-type int8 every convolution
and linear weight as int8 with one scale per output channel read through a
DequantizeLinear (as examples/sd/generate_vae_onnx.py does for the VAE).
--weight-type int4 writes those weights as int4 (opset 21) with one
float32 scale per 32 consecutive input channels and no zero point, except
conv_in and conv_out, which stay int8 per output channel; the model then
declares opset 21, whose operators used here mean what they do in 17.
The operators are those of PyTorch's opset 17 export of these modules:
GroupNorm as Reshape -> InstanceNormalization -> Reshape -> Mul -> Add,
SiLU as x * Sigmoid(x), attention as MatMul, scale, Softmax and MatMul
over [batch, heads, tokens, 40 + ...] views. It needs NumPy.

The inputs are sample [batch, 4, side, side], timestep [1] and
encoder_hidden_states [batch, 77, 768]; the output is the noise
prediction `out`. --inputs-raw PREFIX writes the example's fixed inputs as
raw float32 words: PREFIX.sample.bin (the splitmix64 latent stream of
generate_vae_onnx.py), PREFIX.timestep.bin (981) and PREFIX.context.bin
(the same stream continued, scaled by 0.5); --inputs-header writes them as
the float32 bit patterns of a C header for the example's Host
(sd_unet_sample_words, sd_unet_timestep_word, sd_unet_context_words).
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_vae_onnx import (  # noqa: E402
    INT8,
    Decoder,
    attribute_float,
    attribute_int,
    attribute_ints,
    attribute_string,
    fixed_latent,
    bytes_field,
    packed_ints_field,
    varint_field,
    node_proto,
    raw_tensor,
    value_info_proto,
)

BLOCK_OUT = (320, 640, 1280, 1280)
HEADS = 8
GROUPS = 32
CONTEXT = 768
TOKENS = 77
TIMESTEP = 981.0
INT4 = 22
INT4_BLOCK = 32


class SafeTensors:
    """The tensors of a safetensors file, each read as float32 bytes when it
    is used (fp16 and fp32 files), so that the whole file never exists in
    float32 at once."""

    def __init__(self, path: Path):
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        (length,) = struct.unpack_from("<Q", self.data, 0)
        self.header = json.loads(self.data[8 : 8 + length])
        self.header.pop("__metadata__", None)
        self.base = 8 + length
        for name, entry in self.header.items():
            if entry["dtype"] not in ("F16", "F32"):
                raise RuntimeError(f"{name} is {entry['dtype']}, expected F16 or F32")

    def __contains__(self, name):
        return name in self.header

    def __getitem__(self, name):
        entry = self.header[name]
        start, end = entry["data_offsets"]
        raw = self.data[self.base + start : self.base + end]
        if entry["dtype"] == "F16":
            raw = np.frombuffer(raw, "<f2").astype("<f4").tobytes()
        return tuple(entry["shape"]), raw


def read_safetensors(path: Path):
    """Every tensor as float32 bytes, converted when it is read."""
    return SafeTensors(path)


class UNet(Decoder):
    def __init__(self, tensors, weight_type, batch):
        super().__init__(tensors, "int8" if weight_type == "int4" else weight_type)
        self.batch = batch
        self.int4 = weight_type == "int4"

    def blocked_int4(self, name, shape, raw, axis):
        """The weight `name` as symmetric int4 values in blocks of
        INT4_BLOCK consecutive elements along `axis` (its input channels),
        each with a float32 scale max |w| / 7, round half to even, clamped
        to [-8, 7], read through an opset 21 DequantizeLinear."""
        values = np.frombuffer(raw, "<f4").reshape(shape).astype(np.float64)
        moved = np.moveaxis(values, axis, -1)
        extent = moved.shape[-1]
        blocks = -(-extent // INT4_BLOCK)
        padded = np.zeros(moved.shape[:-1] + (blocks * INT4_BLOCK,))
        padded[..., :extent] = moved
        grouped = padded.reshape(moved.shape[:-1] + (blocks, INT4_BLOCK))
        scales = (np.abs(grouped).max(axis=-1) / 7.0).astype(np.float32)
        safe = np.where(scales == 0, 1.0, scales.astype(np.float64))
        quantized = np.clip(np.rint(grouped / safe[..., None]), -8, 7)
        quantized = quantized.reshape(moved.shape[:-1] + (blocks * INT4_BLOCK,))[..., :extent]
        quantized = np.moveaxis(quantized, -1, axis).astype(np.int8)
        flat = (quantized.ravel() & 0xF).astype(np.uint8)
        if flat.size % 2:
            flat = np.append(flat, np.uint8(0))
        packed = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tobytes()
        scale_values = np.moveaxis(scales, -1, axis)
        self.initializers.append(
            packed_ints_field(1, list(shape)) + varint_field(2, INT4) + bytes_field(8, name + ".quantized")
            + bytes_field(9, packed))
        self.initializers.append(raw_tensor(name + ".scale", list(scale_values.shape),
                                            np.ascontiguousarray(scale_values, "<f4").tobytes()))
        return self.op("DequantizeLinear", [name + ".quantized", name + ".scale"],
                       [attribute_int("axis", axis), attribute_int("block_size", INT4_BLOCK)])

    def dequantized(self, name, shape, raw, axis):
        """generate_vae_onnx's per-channel int8 weights, computed with NumPy:
        scale = max |w| / 127 in float32, round(w / scale) half to even."""
        if not self.quantize:
            return super().dequantized(name, shape, raw, axis)
        # int4 blocks along the input channels (axis 1 of a convolution
        # weight, axis 0 of a transposed linear weight), except the first
        # and last convolutions, which keep int8 per output channel.
        if self.int4 and not name.startswith(("conv_in.", "conv_out.")):
            return self.blocked_int4(name, shape, raw, 1 - axis)
        values = np.frombuffer(raw, "<f4").reshape(shape)
        moved = np.moveaxis(values, axis, 0).reshape(shape[axis], -1)
        scales = (np.abs(moved).max(axis=1).astype(np.float64) / 127.0).astype(np.float32)
        inverse = np.where(scales == 0, 0.0, 1.0 / np.where(scales == 0, 1.0, scales.astype(np.float64)))
        quantized = np.rint(moved.astype(np.float64) * inverse[:, None]).astype(np.int8)
        quantized = np.moveaxis(quantized.reshape([shape[axis]] + [extent for index, extent in enumerate(shape)
                                                                   if index != axis]), 0, axis)
        self.initializers.append(raw_tensor(name + ".quantized", list(shape), quantized.tobytes(), INT8))
        self.initializers.append(raw_tensor(name + ".scale", [shape[axis]], scales.astype("<f4").tobytes()))
        return self.op("DequantizeLinear", [name + ".quantized", name + ".scale"], [attribute_int("axis", axis)])

    def group_norm(self, x, prefix, channels, height, width, epsilon=1e-5):
        grouped = self.op("Reshape", [x, self.int_constant([0, GROUPS, -1])])
        normalized = self.op(
            "InstanceNormalization",
            [grouped, self.float_constant([GROUPS], [1.0] * GROUPS),
             self.float_constant([GROUPS], [0.0] * GROUPS)],
            [attribute_float("epsilon", epsilon)],
        )
        restored = self.op("Reshape", [normalized, self.int_constant([0, channels, height, width])])
        scaled = self.op("Mul", [restored, self.reshaped_weight(prefix + ".weight", [channels, 1, 1])])
        return self.op("Add", [scaled, self.reshaped_weight(prefix + ".bias", [channels, 1, 1])])

    def conv(self, x, prefix, kernel, stride=1):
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
                attribute_ints("strides", [stride, stride]),
            ],
        )

    def linear(self, x, prefix, bias=True):
        shape, raw = self.tensors[prefix + ".weight"]
        rows, columns = shape
        transposed = np.frombuffer(raw, "<f4").reshape(rows, columns).T.copy().tobytes()
        weight = self.dequantized(prefix + ".weight.transposed", [columns, rows], transposed, 1)
        y = self.op("MatMul", [x, weight])
        return self.op("Add", [y, self.weight(prefix + ".bias")]) if bias else y

    def layer_norm(self, x, prefix):
        return self.op(
            "LayerNormalization",
            [x, self.weight(prefix + ".weight"), self.weight(prefix + ".bias")],
            [attribute_int("axis", -1), attribute_float("epsilon", 1e-5)],
        )

    def resnet(self, x, emb, prefix, cin, cout, size):
        h = self.silu(self.group_norm(x, prefix + ".norm1", cin, size, size))
        h = self.conv(h, prefix + ".conv1", 3)
        t = self.linear(self.silu(emb), prefix + ".time_emb_proj")
        h = self.op("Add", [h, self.op("Reshape", [t, self.int_constant([0, cout, 1, 1])])])
        h = self.silu(self.group_norm(h, prefix + ".norm2", cout, size, size))
        h = self.conv(h, prefix + ".conv2", 3)
        shortcut = self.conv(x, prefix + ".conv_shortcut", 1) if cin != cout else x
        return self.op("Add", [shortcut, h])

    def heads(self, x, tokens, channels):
        """[B, N, C] -> [B, heads, N, C / heads]."""
        split = self.op("Reshape", [x, self.int_constant([0, tokens, HEADS, channels // HEADS])])
        return self.op("Transpose", [split], [attribute_ints("perm", [0, 2, 1, 3])])

    def attention(self, x, prefix, channels, tokens, context=None, context_tokens=None):
        source, length = (x, tokens) if context is None else (context, context_tokens)
        query = self.heads(self.linear(x, prefix + ".to_q", bias=False), tokens, channels)
        key = self.heads(self.linear(source, prefix + ".to_k", bias=False), length, channels)
        value = self.heads(self.linear(source, prefix + ".to_v", bias=False), length, channels)
        keys = self.op("Transpose", [key], [attribute_ints("perm", [0, 1, 3, 2])])
        scores = self.op("MatMul", [query, keys])
        scale = 1.0 / math.sqrt(channels // HEADS)
        scores = self.op("Mul", [scores, self.float_constant([], [scale])])
        mixed = self.op("MatMul", [self.op("Softmax", [scores], [attribute_int("axis", -1)]), value])
        mixed = self.op("Transpose", [mixed], [attribute_ints("perm", [0, 2, 1, 3])])
        mixed = self.op("Reshape", [mixed, self.int_constant([0, tokens, channels])])
        return self.linear(mixed, prefix + ".to_out.0")

    def gelu(self, x):
        scaled = self.op("Div", [x, self.float_constant([], [math.sqrt(2.0)])])
        shifted = self.op("Add", [self.op("Erf", [scaled]), self.float_constant([], [1.0])])
        return self.op("Mul", [self.op("Mul", [x, shifted]), self.float_constant([], [0.5])])

    def transformer(self, x, context, prefix, channels, size):
        tokens = size * size
        h = self.group_norm(x, prefix + ".norm", channels, size, size, epsilon=1e-6)
        h = self.conv(h, prefix + ".proj_in", 1)
        h = self.op("Transpose", [h], [attribute_ints("perm", [0, 2, 3, 1])])
        h = self.op("Reshape", [h, self.int_constant([0, tokens, channels])])
        block = prefix + ".transformer_blocks.0"
        h = self.op("Add", [self.attention(self.layer_norm(h, block + ".norm1"), block + ".attn1",
                                           channels, tokens), h])
        h = self.op("Add", [self.attention(self.layer_norm(h, block + ".norm2"), block + ".attn2",
                                           channels, tokens, context, TOKENS), h])
        projected = self.linear(self.layer_norm(h, block + ".norm3"), block + ".ff.net.0.proj")
        inner = 4 * channels
        hidden = self.op("Slice", [projected, self.int_constant([0]), self.int_constant([inner]),
                                   self.int_constant([-1])])
        gate = self.op("Slice", [projected, self.int_constant([inner]), self.int_constant([2 * inner]),
                                 self.int_constant([-1])])
        ff = self.linear(self.op("Mul", [hidden, self.gelu(gate)]), block + ".ff.net.2")
        h = self.op("Add", [ff, h])
        h = self.op("Reshape", [h, self.int_constant([0, size, size, channels])])
        h = self.op("Transpose", [h], [attribute_ints("perm", [0, 3, 1, 2])])
        h = self.conv(h, prefix + ".proj_out", 1)
        return self.op("Add", [h, x])

    def timestep_embedding(self):
        half = BLOCK_OUT[0] // 2
        frequencies = [math.exp(-math.log(10000.0) * index / half) for index in range(half)]
        t = self.op("Unsqueeze", ["timestep", self.int_constant([1])])
        angles = self.op("Mul", [t, self.float_constant([1, half], frequencies)])
        # flip_sin_to_cos: cos first.
        embedding = self.op("Concat", [self.op("Cos", [angles]), self.op("Sin", [angles])],
                            [attribute_int("axis", -1)])
        embedding = self.op("Expand", [embedding, self.int_constant([self.batch, BLOCK_OUT[0]])])
        h = self.silu(self.linear(embedding, "time_embedding.linear_1"))
        return self.linear(h, "time_embedding.linear_2")

    def build(self, side):
        emb = self.timestep_embedding()
        context = "encoder_hidden_states"
        size = side
        x = self.conv("sample", "conv_in", 3)
        skips = [(x, BLOCK_OUT[0], size)]
        channels = BLOCK_OUT[0]
        for block, out in enumerate(BLOCK_OUT):
            prefix = f"down_blocks.{block}"
            for index in range(2):
                x = self.resnet(x, emb, f"{prefix}.resnets.{index}", channels, out, size)
                channels = out
                if block < 3:
                    x = self.transformer(x, context, f"{prefix}.attentions.{index}", out, size)
                skips.append((x, out, size))
            if block < 3:
                x = self.conv(x, f"{prefix}.downsamplers.0.conv", 3, stride=2)
                size //= 2
                skips.append((x, out, size))
        x = self.resnet(x, emb, "mid_block.resnets.0", channels, channels, size)
        x = self.transformer(x, context, "mid_block.attentions.0", channels, size)
        x = self.resnet(x, emb, "mid_block.resnets.1", channels, channels, size)
        for block, out in enumerate(reversed(BLOCK_OUT)):
            prefix = f"up_blocks.{block}"
            for index in range(3):
                skip, skip_channels, _ = skips.pop()
                x = self.op("Concat", [x, skip], [attribute_int("axis", 1)])
                x = self.resnet(x, emb, f"{prefix}.resnets.{index}", channels + skip_channels, out, size)
                channels = out
                if block > 0:
                    x = self.transformer(x, context, f"{prefix}.attentions.{index}", out, size)
            if block < 3:
                resized = self.op(
                    "Resize",
                    [x, "", self.float_constant([4], [1.0, 1.0, 2.0, 2.0])],
                    [
                        attribute_string("coordinate_transformation_mode", "asymmetric"),
                        attribute_string("mode", "nearest"),
                        attribute_string("nearest_mode", "floor"),
                    ],
                )
                size *= 2
                x = self.conv(resized, f"{prefix}.upsamplers.0.conv", 3)
        x = self.silu(self.group_norm(x, "conv_norm_out", channels, size, size))
        x = self.conv(x, "conv_out", 3)
        self.nodes.append(node_proto("Identity", [x], ["out"], "out"))


def _varint(value):
    encoded = bytearray()
    while value >= 0x80:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def write_model(path: Path, nodes, initializers, inputs, outputs, opset=17):
    """Writes the bytes of model_proto(graph_proto(...)) part by part, so the
    initializers are never joined into one more copy of the weights."""
    def field(number, payload):
        return _varint((number << 3) | 2) + _varint(len(payload))

    parts = [(1, item) for item in nodes] + [(2, None)] + [(5, item) for item in initializers]
    parts += [(11, item) for item in inputs] + [(12, item) for item in outputs]
    name = "sd15_unet".encode()
    size = 0
    for number, payload in parts:
        if payload is None:
            size += len(field(2, name)) + len(name)
        else:
            size += len(field(number, payload)) + len(payload)
    with path.open("wb") as stream:
        stream.write(varint_field(1, 8) + bytes_field(2, "udoncl"))
        stream.write(_varint((7 << 3) | 2) + _varint(size))
        for number, payload in parts:
            if payload is None:
                stream.write(field(2, name) + name)
            else:
                stream.write(field(number, payload))
                stream.write(payload)
        opset_import = bytes_field(1, "") + varint_field(2, opset)
        stream.write(field(8, opset_import) + opset_import)


def fixed_inputs(side, batch):
    """The example's sample, timestep and encoder hidden states."""
    count = batch * 4 * side * side
    stream = np.asarray(fixed_latent(count + batch * TOKENS * CONTEXT), np.float32)
    sample = stream[:count].reshape(batch, 4, side, side)
    context = (stream[count:] * np.float32(0.5)).reshape(batch, TOKENS, CONTEXT)
    return sample, np.array([TIMESTEP], np.float32), context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--latent-side", type=int, default=64)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--weight-type", choices=("int4", "int8", "float32"), default="int8")
    parser.add_argument("--inputs-raw", type=Path)
    parser.add_argument("--inputs-header", type=Path)
    args = parser.parse_args()
    if args.latent_side < 8 or args.latent_side % 8:
        parser.error("--latent-side must be a positive multiple of 8")
    if args.batch < 1:
        parser.error("--batch must be positive")
    side, batch = args.latent_side, args.batch
    unet = UNet(read_safetensors(args.weights), args.weight_type, batch)
    unet.build(side)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model(
        args.output,
        unet.nodes,
        unet.initializers,
        [value_info_proto("sample", [batch, 4, side, side]), value_info_proto("timestep", [1]),
         value_info_proto("encoder_hidden_states", [batch, TOKENS, CONTEXT])],
        [value_info_proto("out", [batch, 4, side, side])],
        opset=21 if args.weight_type == "int4" else 17,
    )
    sample, timestep, context = fixed_inputs(side, batch)
    if args.inputs_raw:
        for name, array in (("sample", sample), ("timestep", timestep), ("context", context)):
            Path(f"{args.inputs_raw}.{name}.bin").write_bytes(array.astype("<f4").tobytes())
    if args.inputs_header:
        write_header(args.inputs_header, sample, timestep, context)


def write_header(path: Path, sample, timestep, context):
    def words(array):
        return np.ascontiguousarray(array, "<f4").view("<u4").ravel()

    lines = [
        "/* Generated by examples/sd/generate_unet_onnx.py: the fixed UNet inputs",
        f" * (sample {list(sample.shape)}, timestep {float(timestep[0])}, encoder hidden",
        f" * states {list(context.shape)}) as float32 bit patterns. */",
        f"#define SD_UNET_SAMPLE_WORDS {sample.size}",
        f"#define SD_UNET_CONTEXT_WORDS {context.size}",
        f"static const unsigned int sd_unet_timestep_word = 0x{int(words(timestep)[0]):08x}u;",
    ]
    for name, array in (("sample", sample), ("context", context)):
        values = words(array)
        lines.append(f"static const unsigned int sd_unet_{name}_words[{values.size}] = {{")
        for start in range(0, values.size, 8):
            lines.append("    " + ", ".join(f"0x{int(word):08x}u" for word in values[start : start + 8]) + ",")
        lines.append("};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
