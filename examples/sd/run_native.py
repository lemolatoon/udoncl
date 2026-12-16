"""Run an SD UNet, VAE, or text encoder on a Native Device and compare a reference.

usage: python examples/sd/run_native.py MODEL.onnx --build-dir BUILD
           --output OUTDIR --reference WANT.npy [--input NAME=FILE.npy ...]
           [--atol TOLERANCE] [--timeout-hours 8]

BUILD supplies the pinned compiler, LLVM and Native runtime. Compile the
ONNX graph and its OpenCL C Host into a Native artifact, then link the Host
ahead of time with Clang. The Windows D3D11 hardware adapter is selected by
UDONCL_NATIVE_D3D11_DEVICE ("hardware" or "hardware:NAME").

Inputs are float32 or int64 NumPy arrays. The first graph output is saved
as output0.bin, checked for finiteness, and compared with WANT.npy.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.native_aot import NativeAOT, SUFFIX, cmake_string, hardware_device  # noqa: E402


def describe_ports(graph, feeds, reference):
    import numpy as np
    from onnx import TensorProto

    dtypes = {TensorProto.FLOAT: np.dtype("<f4"), TensorProto.INT64: np.dtype("<i8")}
    symbols = {}

    def port(item, shape=None):
        tensor = item.type.tensor_type
        if tensor.elem_type not in dtypes or not tensor.HasField("shape"):
            raise ValueError(f"{item.name}: expected a shaped float32 or int64 tensor")
        dimensions = tensor.shape.dim
        if shape is None:
            shape = tuple(
                dimension.dim_value if dimension.HasField("dim_value")
                else symbols.get(dimension.dim_param, 0)
                for dimension in dimensions
            )
        if len(dimensions) != len(shape) or any(extent < 1 for extent in shape):
            raise ValueError(f"{item.name}: expected a nonempty tensor of rank {len(dimensions)}")
        for dim, extent in zip(dimensions, shape):
            if dim.HasField("dim_value") and dim.dim_value != extent:
                raise ValueError(f"{item.name}: extent {extent} does not match {dim.dim_value}")
            if dim.dim_param and symbols.setdefault(dim.dim_param, extent) != extent:
                raise ValueError(f"{item.name}: inconsistent dimension {dim.dim_param}")
        return item.name, shape, dtypes[tensor.elem_type]

    names = {item.name for item in graph.input}
    if names != feeds.keys():
        missing = sorted(names - feeds.keys())
        extra = sorted(feeds.keys() - names)
        raise ValueError(f"ONNX inputs missing {missing}, unexpected {extra}")
    inputs = [port(item, feeds[item.name].shape) for item in graph.input]
    for name, _, dtype in inputs:
        if feeds[name].dtype.newbyteorder("<") != dtype:
            raise ValueError(f"{name}: expected {dtype.name} input")
    if not graph.output:
        raise ValueError("the ONNX graph has no output")
    outputs = [port(graph.output[0], reference.shape)]
    outputs.extend(port(item) for item in graph.output[1:])
    if outputs[0][2] != np.dtype("<f4"):
        raise ValueError("the first ONNX output must be float32")
    return inputs, outputs, symbols


def write_port_table(path, inputs, outputs):
    lines = []
    for kind, ports in (("INPUTS", inputs), ("OUTPUTS", outputs)):
        entries = []
        for index, (name, shape, dtype) in enumerate(ports):
            slot = f"{kind.lower()}_{index}"
            words = math.prod(shape) * dtype.itemsize // 4
            if words >= 1 << 30:
                raise ValueError(f"{name}: tensor exceeds the 32-bit Host address space")
            name_bytes = ", ".join(map(str, name.encode("utf-8")))
            dimensions = ", ".join(map(str, shape)) or "0"
            lines.extend((
                f"static const char {slot}_name[] = {{{name_bytes}, 0}};",
                f"static const int64_t {slot}_dims[] = {{{dimensions}}};",
                f"enum {{ {slot}_rank = {len(shape)}, {slot}_capacity_words = {words} }};",
                f"static uint32_t {slot}_words[{words}];",
            ))
            entries.append(f"apply({slot}, {index})")
        lines.append(f"#define UDONCL_TEST_{kind}(apply) " + " ".join(entries))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_model(native, model, inputs, outputs, dimensions, output):
    directory = output / "native-project"
    directory.mkdir(parents=True, exist_ok=True)
    host = ROOT / "tools/native-onnx/host.c"
    write_port_table(directory / "fixture-model.h", inputs, outputs)
    options = ""
    if dimensions:
        bindings = " ".join(cmake_string(f"{name}={extent}") for name, extent in dimensions.items())
        options = f" DIMENSIONS {bindings}"
    (directory / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(native_onnx_model LANGUAGES NONE)\n"
        "find_package(UdonCL 0.1 CONFIG REQUIRED)\n"
        "find_package(UdonONNXOperators 0.1 CONFIG REQUIRED)\n"
        "find_package(UdonONNXRuntime 0.1 CONFIG REQUIRED)\n"
        "find_package(UdonATen 0.1 CONFIG REQUIRED)\n"
        "find_package(UdonBLAS 0.1 CONFIG REQUIRED)\n"
        f"udoncl_add_onnx_host_library(model MODEL model {cmake_string(model)}{options})\n"
        f"udoncl_add_host_library(app {cmake_string(host)})\n"
        f"target_include_directories(app INTERFACE {cmake_string(directory)})\n"
        'target_include_directories(app INTERFACE "${UdonONNXRuntime_INCLUDE_DIRS}")\n'
        "target_compile_definitions(app INTERFACE UDONCL_NATIVE_ONNX_BULK_IO=1)\n"
        "udoncl_add_native_library(model-native HOST_LIBRARIES app model "
        "UdonONNXRuntime::UdonONNXRuntime LIBRARIES "
        "UdonONNXOperators::UdonONNXOperators UdonATen::UdonATen UdonBLAS::UdonBLAS "
        "OMIT_INTERMEDIATE_IR)\n",
        encoding="utf-8",
    )
    build = directory / "build"
    native.configure(directory, build)
    return native.build_target(build, "model-native")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--input", action="append", default=[], metavar="NAME=FILE.npy")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--timeout-hours", type=float, default=8.0)
    args = parser.parse_args()

    import numpy as np
    import onnx

    if not math.isfinite(args.timeout_hours) or args.timeout_hours <= 0:
        parser.error("--timeout-hours must be positive and finite")
    if args.atol is not None and (not math.isfinite(args.atol) or args.atol < 0):
        parser.error("--atol must be nonnegative and finite")
    start = time.monotonic()
    try:
        device = hardware_device()
        native = NativeAOT(args.build_dir, args.timeout_hours * 3600, device=device)
        feeds = {}
        for item in args.input:
            name, _, path = item.partition("=")
            if not name or not path or name in feeds:
                raise ValueError(f"invalid or repeated --input {item!r}; use NAME=FILE.npy")
            feeds[name] = np.load(path)
        model = args.model.resolve()
        graph = onnx.load(str(model), load_external_data=False).graph
        want = np.load(args.reference)
        inputs, outputs, dimensions = describe_ports(graph, feeds, want)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        artifact = build_model(native, model, inputs, outputs, dimensions, output)
        executable = native.link(
            artifact, ROOT / "tools/native-onnx/main.c", output / f"onnx-run{SUFFIX}",
        )
        print("compiled", round(time.monotonic() - start, 1), "s", flush=True)
        feed_paths = []
        for index, (name, _, dtype) in enumerate(inputs):
            file = output / f"input{index}.bin"
            np.asarray(feeds[name], dtype=dtype, order="C").tofile(file)
            feed_paths.append(file)
        temporary = output / "output0.tmp"
        native.run([executable, artifact, temporary, *feed_paths])
        got = np.fromfile(temporary, dtype="<f4").reshape(want.shape)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"run_native.py: {error}\n")

    error = np.abs(got - want)
    finite = bool(np.isfinite(got).all())
    worst = float(np.nanmax(error))
    print(
        "device", device, "finite", finite, "max abs err", worst, "mean err", float(np.nanmean(error)),
        "max |want|", float(np.abs(want).max()), "seconds", round(time.monotonic() - start, 1),
    )
    if not finite or not np.isfinite(worst) or (args.atol is not None and worst > args.atol):
        sys.exit(1)
    try:
        temporary.replace(output / "output0.bin")
    except OSError as error:
        parser.exit(2, f"run_native.py: {error}\n")


if __name__ == "__main__":
    main()
