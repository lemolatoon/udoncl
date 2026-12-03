"""Write the Stable Diffusion 1.5 text encoder (CLIP ViT-L/14) as an ONNX model.

usage: generate_text_encoder_onnx.py WEIGHTS.safetensors -o MODEL.onnx
           [--batch 2] [--weight-type int4|int8|float32]
           [--prompt TEXT] [--prompt-header HEADER.h] [--prompt-json PROMPTS.json]

The graph is transformers' CLIPTextModel for the SD 1.5 text encoder
(openai/clip-vit-large-patch14's text tower: 12 layers of width 768 with 12
heads, an MLP of width 3072 with quick GELU, 77 positions), returning
last_hidden_state as diffusers conditions the UNet on it: the token
embedding (Gather) plus the position embedding, then per layer LayerNorm,
causal self-attention (q, k and v projections with bias, q scaled by
1 / sqrt(64), scores plus a causal mask of float32's lowest value above the
diagonal, Softmax, out_proj) and its residual, LayerNorm, fc1, x *
Sigmoid(1.702 x), fc2 and its residual, and the final LayerNorm (eps 1e-5
throughout). The input is input_ids int64 [batch, 77]; the output is
last_hidden_state [batch, 77, 768]. The shapes are read from the
checkpoint, heads of 64 channels.

It reads the fp16 weights (scripts/fetch_sd15_weights.py text_encoder) as
float32. --weight-type int4 (the default) stores the weight of every linear
layer as int4 (opset 21) in blocks of 32 input channels with a float32
scale and no zero point, read through a blocked DequantizeLinear, as
generate_unet_onnx.py does for the UNet; int8 stores them with one scale
per output channel (opset 17); float32 keeps them. The embeddings and the
LayerNorm parameters stay float32. It needs NumPy.

--prompt-header writes the example's fixed prompt (--prompt) as the UTF-16
code units of a C header for the Host (SD_PROMPT_LENGTH and
sd_prompt_units), and --prompt-json the batch's prompts (the empty prompt
of classifier-free guidance, then --prompt) for the oracle.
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
from generate_unet_onnx import SafeTensors, UNet  # noqa: E402
from generate_vae_onnx import (  # noqa: E402
    attribute_int,
    attribute_ints,
    graph_proto,
    model_proto,
    node_proto,
    raw_tensor,
    value_info_proto,
)

HEAD_WIDTH = 64
INT64 = 7
PROMPT = "a photograph of an astronaut riding a horse"


class TextEncoderTensors(SafeTensors):
    """The float tensors of the text encoder's safetensors file; the integer
    buffer text_model.embeddings.position_ids (0 to 76) is left out."""

    def __init__(self, path: Path):
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        (length,) = struct.unpack_from("<Q", self.data, 0)
        header = json.loads(self.data[8 : 8 + length])
        header.pop("__metadata__", None)
        self.base = 8 + length
        self.header = {}
        for name, entry in header.items():
            if entry["dtype"] in ("F16", "F32"):
                self.header[name] = entry
            elif name != "text_model.embeddings.position_ids":
                raise RuntimeError(f"{name} is {entry['dtype']}, expected F16 or F32")


class TextEncoder(UNet):
    """The graph of the checkpoint's shapes: the width and the vocabulary of
    the token embedding, the positions of the position embedding, the
    number of layers, and heads of HEAD_WIDTH channels (77 positions, 768
    channels in 12 heads and 12 layers for SD 1.5)."""

    def __init__(self, tensors, weight_type, batch):
        super().__init__(tensors, weight_type, batch)
        self.vocabulary, self.width = self.tensors["text_model.embeddings.token_embedding.weight"][0]
        self.tokens = self.tensors["text_model.embeddings.position_embedding.weight"][0][0]
        self.layers = 0
        while f"text_model.encoder.layers.{self.layers}.self_attn.q_proj.weight" in self.tensors:
            self.layers += 1
        self.head_count = self.width // HEAD_WIDTH

    def heads(self, x):
        """[B, T, C] -> [B, C / 64, T, 64]."""
        split = self.op("Reshape", [x, self.int_constant([0, self.tokens, self.head_count, HEAD_WIDTH])])
        return self.op("Transpose", [split], [attribute_ints("perm", [0, 2, 1, 3])])

    def causal_mask(self):
        """[1, 1, T, T]: 0 on and below the diagonal, float32's lowest
        value above it, as transformers' causal attention mask."""
        tokens = self.tokens
        mask = np.triu(np.full((tokens, tokens), np.finfo(np.float32).min, np.float32), 1)
        name = "causal_mask"
        self.initializers.append(raw_tensor(name, [1, 1, tokens, tokens], mask.astype("<f4").tobytes()))
        return name

    def attention(self, x, prefix, mask):
        scale = self.float_constant([], [1.0 / math.sqrt(HEAD_WIDTH)])
        query = self.heads(self.op("Mul", [self.linear(x, prefix + ".q_proj"), scale]))
        key = self.heads(self.linear(x, prefix + ".k_proj"))
        value = self.heads(self.linear(x, prefix + ".v_proj"))
        keys = self.op("Transpose", [key], [attribute_ints("perm", [0, 1, 3, 2])])
        scores = self.op("Add", [self.op("MatMul", [query, keys]), mask])
        mixed = self.op("MatMul", [self.op("Softmax", [scores], [attribute_int("axis", -1)]), value])
        mixed = self.op("Transpose", [mixed], [attribute_ints("perm", [0, 2, 1, 3])])
        mixed = self.op("Reshape", [mixed, self.int_constant([0, self.tokens, self.width])])
        return self.linear(mixed, prefix + ".out_proj")

    def quick_gelu(self, x):
        scaled = self.op("Mul", [x, self.float_constant([], [1.702])])
        return self.op("Mul", [x, self.op("Sigmoid", [scaled])])

    def layer(self, x, prefix, mask):
        h = self.attention(self.layer_norm(x, prefix + ".layer_norm1"), prefix + ".self_attn", mask)
        x = self.op("Add", [x, h])
        h = self.linear(self.layer_norm(x, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        h = self.linear(self.quick_gelu(h), prefix + ".mlp.fc2")
        return self.op("Add", [x, h])

    def build(self):
        embeddings = "text_model.embeddings"
        tokens = self.op("Gather", [self.weight(embeddings + ".token_embedding.weight"), "input_ids"],
                         [attribute_int("axis", 0)])
        x = self.op("Add", [tokens, self.weight(embeddings + ".position_embedding.weight")])
        mask = self.causal_mask()
        for index in range(self.layers):
            x = self.layer(x, f"text_model.encoder.layers.{index}", mask)
        x = self.layer_norm(x, "text_model.final_layer_norm")
        self.nodes.append(node_proto("Identity", [x], ["last_hidden_state"], "last_hidden_state"))


def utf16_units(text: str) -> list[int]:
    encoded = text.encode("utf-16-le")
    return [int.from_bytes(encoded[index : index + 2], "little") for index in range(0, len(encoded), 2)]


def write_prompt_header(path: Path, prompt: str):
    units = utf16_units(prompt)
    lines = [
        "/* Generated by examples/sd/generate_text_encoder_onnx.py: the fixed prompt",
        f" * {json.dumps(prompt)} as UTF-16 code units. */",
        "#include <stdint.h>",
        f"#define SD_PROMPT_LENGTH {len(units)}",
        f"static const uint16_t sd_prompt_units[{max(1, len(units))}] = {{",
    ]
    for start in range(0, len(units), 12):
        lines.append("    " + ", ".join(f"0x{unit:04x}u" for unit in units[start : start + 12]) + ",")
    if not units:
        lines.append("    0u,")
    lines.append("};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--weight-type", choices=("int4", "int8", "float32"), default="int4")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--prompt-header", type=Path)
    parser.add_argument("--prompt-json", type=Path)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    encoder = TextEncoder(TextEncoderTensors(args.weights), args.weight_type, args.batch)
    encoder.build()
    tokens, width = encoder.tokens, encoder.width
    graph = graph_proto(
        "sd15_text_encoder",
        encoder.nodes,
        encoder.initializers,
        [value_info_proto("input_ids", [args.batch, tokens], INT64)],
        [value_info_proto("last_hidden_state", [args.batch, tokens, width])],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(model_proto(graph, opset=21 if args.weight_type == "int4" else 17))
    if args.prompt_header:
        write_prompt_header(args.prompt_header, args.prompt)
    if args.prompt_json:
        prompts = ([""] + [args.prompt] * (args.batch - 1)) if args.batch > 1 else [args.prompt]
        args.prompt_json.write_text(json.dumps({"prompts": prompts}, ensure_ascii=False) + "\n",
                                    encoding="utf-8")


if __name__ == "__main__":
    main()
