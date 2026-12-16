"""Validate the artifact of the LFM2 chat example.

examples/lfm2-chat builds program lfm2_chat with the binding
UdonclLfm2ChatBinding. Its public API is exactly the nine exports of
lfm2_chat.c, those of tests/infrastructure/fixtures/tinyllama-chat; only ReadStreamedText may run
while Generate is pending. The model's Device buffers are RGBA32 float
texels. It runs one position per run: of its 16 layers, the 6 attention
layers keep a past bounded by capacity - 1 rows whose presents are in-place
Concat pairs of their pasts, and the 10 short-convolution layers a fixed
[1, 2048, 3] state. Every graph tensor stays a private buffer, and the Host
launches its own ArgMax kernel (lfm2_argmax, one work item over the 65536
logits).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def _load(name: str):
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_chat = _load("validate_tinyllama_chat_artifact")
require = _chat.require
validate_tensor = _chat.validate_tensor
validate_exports = _chat.validate_exports
# The same nine exports, busy contract and binding API as the TinyLlama chat
# example.
EXPORTS = _chat.EXPORTS
ALLOWED_WHILE_BUSY = _chat.ALLOWED_WHILE_BUSY
BINDING_METHODS = _chat.BINDING_METHODS

PROGRAM = "lfm2_chat"
BINDING_CLASS = "UdonclLfm2ChatBinding"
ARGMAX_KERNEL = "lfm2_argmax"
TRITON_ARGMAX_KERNEL = "lfm2_argmax_triton"
LOGITS = 65536
LAYERS = 16
ATTENTION_LAYERS = (2, 5, 8, 10, 12, 14)
CONV_DIMENSIONS = [1, 2048, 3]


def validate_tensors(binding: dict, capacity: int) -> tuple[int, int]:
    inputs = binding.get("inputs")
    outputs = binding.get("outputs")
    require(isinstance(inputs, list) and len(inputs) == 25, "expected 25 inputs")
    require(isinstance(outputs, list) and len(outputs) == 23, "expected 23 outputs")
    validate_tensor(inputs[0], index=0, name="input_ids", data_type="int64",
                    dimensions=[1, 1], logical_bytes=8)
    validate_tensor(inputs[1], index=1, name="attention_mask", data_type="int64",
                    dimensions=[1, -1], logical_bytes=8 * capacity,
                    bounds=[0, capacity])
    validate_tensor(inputs[2], index=2, name="position_ids", data_type="int64",
                    dimensions=[1, 1], logical_bytes=8)
    validate_tensor(outputs[0], index=0, name="logits", data_type="float32",
                    dimensions=[1, 1, LOGITS], logical_bytes=4 * LOGITS)
    concats = []
    input_index, output_index = 3, 1
    for layer in range(LAYERS):
        if layer in ATTENTION_LAYERS:
            for kind in ("key", "value"):
                validate_tensor(
                    inputs[input_index], index=input_index,
                    name=f"past_key_values.{layer}.{kind}", data_type="float32",
                    dimensions=[1, 8, -1, 64], logical_bytes=4 * 8 * (capacity - 1) * 64,
                    bounds=[0, 0, capacity - 1, 0],
                )
                validate_tensor(
                    outputs[output_index], index=output_index,
                    name=f"present.{layer}.{kind}", data_type="float32",
                    dimensions=[1, 8, -1, 64], logical_bytes=4 * 8 * capacity * 64,
                    bounds=[0, 0, capacity, 0],
                )
                concats.append({"input": input_index, "output": output_index, "axis": 2})
                input_index += 1
                output_index += 1
        else:
            validate_tensor(inputs[input_index], index=input_index,
                            name=f"past_conv.{layer}", data_type="float32",
                            dimensions=CONV_DIMENSIONS, logical_bytes=4 * 2048 * 3)
            validate_tensor(outputs[output_index], index=output_index,
                            name=f"present_conv.{layer}", data_type="float32",
                            dimensions=CONV_DIMENSIONS, logical_bytes=4 * 2048 * 3)
            input_index += 1
            output_index += 1
    require(binding.get("in_place_concats") == concats,
            "the presents are not in-place Concat pairs of their pasts")
    return len(inputs), len(outputs)


def validate_artifact(artifact: Path, capacity: int = 32768, *,
                      triton_argmax: bool = False,
                      triton_rms_norm: bool = False) -> dict[str, int]:
    require(2 <= capacity <= 32768, "capacity must be from 2 to 32768")
    manifest_path = artifact / "manifest.json"
    require(manifest_path.is_file(), f"artifact has no manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    program = manifest.get("program", {})
    require(program.get("name") == PROGRAM, "artifact has an unexpected program")
    require(program.get("binding_class") == BINDING_CLASS,
            "artifact has an unexpected generated U# binding class")
    require(program.get("texel_format") == "rgba32_float",
            "the LFM2 chat example stores its Device buffers as rgba32_float texels")
    validate_exports(manifest)

    binding = manifest.get("onnx_binding")
    require(isinstance(binding, dict), "artifact has no generated ONNX binding")
    inputs, outputs = validate_tensors(binding, capacity)

    device = manifest.get("device", {})
    buffers = device.get("buffers")
    require(isinstance(buffers, list), "artifact has no Device buffers")
    require(not any(item.get("public_access") for item in buffers),
            "the chat example has no public buffers")

    # The user ArgMax kernel: an id above the library kernels, one work
    # item, reading the logits and writing one word.
    kernels = {item.get("name"): item for item in device.get("kernels", [])}
    argmax_name = TRITON_ARGMAX_KERNEL if triton_argmax else ARGMAX_KERNEL
    argmax = kernels.get(argmax_name)
    require(argmax is not None, f"artifact does not list the {argmax_name} kernel")
    require(isinstance(argmax.get("id"), int) and argmax["id"] >= 1024,
            f"{argmax_name}: not a user kernel id")
    require(argmax.get("global_size") == [1, 1, 1], f"{argmax_name}: invalid NDRange")
    require([item.get("required_bytes") for item in argmax.get("args", [])
             if item.get("kind") == "buffer"] == [4 * LOGITS, 4],
            f"{argmax_name}: invalid buffer arguments")
    if triton_rms_norm:
        for name, words, arguments in (
            ("rms_norm_square_sum", 32, [("buffer", 8192), ("buffer", 128)]),
            ("rms_norm_weighted", 2048, [("buffer", 8192), ("buffer", 128),
                                         ("buffer", 8192), ("buffer", 8192), ("f32", None)]),
        ):
            kernel = kernels.get(name)
            require(kernel is not None, f"artifact does not list the {name} kernel")
            require(kernel.get("global_size") == [words, 1, 1], f"{name}: invalid NDRange")
            require([(item.get("kind"), item.get("required_bytes"))
                     for item in kernel.get("args", [])] == arguments,
                    f"{name}: invalid arguments")

    binding_source = artifact / program.get("binding_source", "binding.cs")
    require(binding_source.is_file(), "artifact has no generated U# binding")
    source = binding_source.read_text(encoding="utf-8")
    for method in BINDING_METHODS:
        require(method in source, f"chat binding is missing API: {method}")
    for forbidden in ("StartRun", "TryWrite", "StartRead", "udon_string_t"):
        require(forbidden not in source,
                f"chat binding exposes internal model API: {forbidden}")
    return {"inputs": inputs, "outputs": outputs, "buffers": len(buffers),
            "kernels": len(kernels), "argmax_id": argmax["id"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--triton-argmax", action="store_true")
    parser.add_argument("--triton-rms-norm", action="store_true")
    args = parser.parse_args()
    summary = validate_artifact(args.artifact.resolve(), args.capacity,
                                triton_argmax=args.triton_argmax,
                                triton_rms_norm=args.triton_rms_norm)
    print(f"lfm2_chat_example=passed capacity={args.capacity} "
          + " ".join(f"{name}={value}" for name, value in summary.items()))


if __name__ == "__main__":
    main()
