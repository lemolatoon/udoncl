"""Record the models of an ONNX Host library for a natively compiled Host.

A Host C program compiled natively (with the real UdonONNX runtime,
lib/Runtime/OpenCL/OpenCLAOT.c and the libraries) needs the generated
dispatchers of its models: udononnxGeneratedGetModel, Create, BindMemory,
Run and Dispose. They are Host MLIR that becomes Udon, so the native build
replays what they do instead (onnx_native_host.cpp). This module records
it: the generated Create and Run of each model are interpreted
(onnx_host_interpreter.py, as onnx_native_harness.py does) with every graph
input and output bound to a buffer of the model's own, and the Device work
they record is written as a model file:

    model <name>
    vertex <hlsl>
    fused <kernel line>                  (onnx_host_trace.cpp)
    input <name> <type> <rank> <dimension>... <buffer> <words>
    output <name> <type> <rank> <dimension>... <buffer> <words>
    %create
    <trace commands of Create>
    %run
    <trace commands of Run>

<type> is the udonclDataType_t of the tensor (3 int64, 6 float32) and
<buffer> the hexadecimal handle of the buffer the recorded Run reads the
tensor from or writes it to. The native Run copies each bound input into
its buffer, replays the Run commands and copies each output buffer into
the bound one. The handles of a model start at its `base` so the buffers of
several live models never meet. Run is recorded twice and must record the
same commands both times, except that the first one also creates and
writes the static tensors, which the model file does in Create: the replay
assumes a Run does not depend on the earlier ones. Tensors with a dynamic
axis are not supported.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_host_interpreter import Pointer  # noqa: E402
from onnx_native_harness import POISON  # noqa: E402

DATA_TYPES = {1: 6, 7: 3}  # ONNX FLOAT -> UDONCL_DATA_FLOAT32, INT64 -> INT64
WORDS_PER_ELEMENT = {6: 1, 3: 2}
# The commands that make a static tensor.
STATIC_COMMANDS = ("buffer", "words", "load")


def trace_lines(host):
    """The trace commands the Host recorded since the last call, in the
    format of onnx_host_trace.cpp."""
    lines = []
    for entry in host.trace:
        if entry[0] == "buffer":
            lines.append(f"buffer {entry[1]:x} {entry[2]}")
        elif entry[0] == "words":
            lines.append(f"words {entry[1]:x} {len(entry[2])} " + " ".join(f"{word:x}" for word in entry[2]))
        elif entry[0] == "load":
            lines.append(f"load {entry[1]:x} {entry[3]} {entry[2]}")
        elif entry[0] == "dispatch":
            lines.append(f"dispatch {entry[1]} {len(entry[2])} " + " ".join(f"{word:x}" for word in entry[2]))
        elif entry[0] == "copy":
            lines.append(
                "copy " + " ".join(f"{value:x}" if index < 2 else str(value) for index, value in enumerate(entry[1:]))
            )
        else:
            raise AssertionError(entry)
    host.trace.clear()
    return lines


def tensors(model):
    """(name, udonclDataType_t, dimensions) of the graph inputs and outputs
    of the ONNX `model` (onnx.ModelProto)."""
    initializers = {item.name for item in model.graph.initializer}

    def describe(item):
        tensor = item.type.tensor_type
        if tensor.elem_type not in DATA_TYPES:
            raise ValueError(f"{item.name}: element type {tensor.elem_type} is not supported")
        dimensions = []
        for dimension in tensor.shape.dim:
            if not dimension.HasField("dim_value"):
                raise ValueError(f"{item.name}: a dynamic axis is not supported")
            dimensions.append(dimension.dim_value)
        return item.name, DATA_TYPES[tensor.elem_type], dimensions

    inputs = [describe(item) for item in model.graph.input if item.name not in initializers]
    outputs = [describe(item) for item in model.graph.output]
    return inputs, outputs


def write_model(harness, name, host_mlir, static_data, onnx_path, base, path):
    """Writes the model file of model `name` (its finalized Host module
    `host_mlir` and static data directory, as udoncl_add_onnx_host_library
    writes them, and its ONNX graph `onnx_path`) to `path`; its buffer
    handles start at `base`. Returns the number of Run commands."""
    import onnx

    host, kernels, partial = harness.load_library(Path(host_mlir), Path(static_data), name)
    if partial:
        raise ValueError(f"{name}: partial-output kernels are not supported")
    model = onnx.load(str(onnx_path), load_external_data=False)
    inputs, outputs = tensors(model)
    host.next_handle = base
    queue = Pointer("opaque", 0x51)
    status = host.call("udononnxGeneratedCreate", 0, queue)
    if status != 0:
        raise RuntimeError(f"{name}: udononnxGeneratedCreate returned {status}")
    create = trace_lines(host)
    lines = [f"model {name}", f"vertex {harness.vertex_shader}", *kernels]
    fills = []
    for output, group in ((0, inputs), (1, outputs)):
        for index, (tensor, data_type, dimensions) in enumerate(group):
            words = WORDS_PER_ELEMENT[data_type]
            for dimension in dimensions:
                words *= dimension
            pointer = host.create_buffer(words)
            status = host.call("udononnxGeneratedBindMemory", 0, output, index, pointer, 0, 0)
            if status != 0:
                raise RuntimeError(f"{name}: binding {tensor} returned {status}")
            lines.append(
                f"{'output' if output else 'input'} {tensor} {data_type} {len(dimensions)} "
                + "".join(f"{dimension} " for dimension in dimensions)
                + f"{pointer.key:x} {words}"
            )
            fills.append(f"fill {pointer.key:x} {POISON:x}")
    create += trace_lines(host) + fills
    runs = []
    for _ in range(2):
        status = host.call("udononnxGeneratedRun", 0, queue, Pointer("alloca", 0))
        if status != 0:
            raise RuntimeError(f"{name}: udononnxGeneratedRun returned {status}")
        runs.append(trace_lines(host))
    # The first Run also creates and writes the static tensors; the replay
    # does that in Create.
    setup = [line for line in runs[0] if line.split()[0] in STATIC_COMMANDS and line not in runs[1]]
    if [line for line in runs[0] if line not in setup] != runs[1]:
        raise RuntimeError(f"{name}: a second Run records other commands than the first")
    create += setup
    Path(path).write_text("\n".join([*lines, "%create", *create, "%run", *runs[1]]) + "\n", encoding="utf-8")
    return len(runs[1])
