"""Check that static attention tiles reuse Host issue sites and match ONNX Runtime."""

from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy
import onnx
from onnx import TensorProto, helper
import onnxruntime

from onnx_native_harness import Harness, Session, as_float, float_words, read_words


ROOT = Path(__file__).resolve().parents[2]
KEYS = 1024
DEPTH = 4
ROWS_PER_TILE = 8
DEVICE_BUDGET = 2_000_000
BUDGET = f"device_cost={DEVICE_BUDGET},fragment_weight=16"
# 8→32 adds two binary carry levels. Each adds two sites and two buffers.
MAX_CARRY_GROWTH = 4


def write_model(path, rows):
    def shaped(name, dimensions):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, *dimensions])

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["query", "key"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["probability"], axis=-1),
            helper.make_node("MatMul", ["probability", "value"], ["attention"]),
            helper.make_node("Relu", ["attention"], ["result"]),
        ],
        "tiled_attention",
        [shaped("query", [rows, DEPTH]), shaped("key", [DEPTH, KEYS]), shaped("value", [KEYS, DEPTH])],
        [shaped("result", [rows, DEPTH])],
    )
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=8),
        path,
    )


def run(*command):
    result = subprocess.run(command, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, (command, result.stdout, result.stderr)
    return result.stdout


def build_host(optimizer, frontend, root, rows):
    model = root / f"query-{rows}.onnx"
    host = model.with_suffix(".mlir")
    metadata = root / f"query-{rows}-metadata.json"
    tensors = root / f"query-{rows}-static"
    write_model(model, rows)
    run(
        sys.executable, ROOT / "scripts/compile_onnx_mlir.py", model, "-o", host,
        "--frontend", frontend, "--lower-to-host", "--model-name", "attention",
        "--static-data-directory", tensors, "--host-metadata", metadata,
        "--device-work-budget", BUDGET, "--device-texel-format", "rgba32_float",
    )
    text = run(optimizer, host)
    sites = len(re.findall(r"\bcall @__vrc_opencl_dispatch_", text))
    handles = json.loads(metadata.read_text(encoding="utf-8"))["mutable_handle_capacity"]
    return model, host, tensors, sites, handles


def build_unity(compiler, clang, llvm_link, harness, case, rows):
    _, onnx_host, tensors, _, handles = case
    root = harness.output / f"unity-{rows}"
    root.mkdir()

    def compile_c(source, name, *options):
        output = root / f"{name}.bc"
        run(
            clang, "-target", "spir-unknown-unknown", "-x", "c", "-std=c11",
            "-nostdlibinc", "-Xclang", "-fdefault-calling-conv=cdecl", "-O1",
            "-fno-inline", "-fno-discard-value-names", "-fomit-frame-pointer",
            "-ffp-contract=off", "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "third_party/OpenCL-Headers"),
            "-I" + str(ROOT / "libraries/udononnxruntime/include"),
            *options, "-emit-llvm", "-c", source, "-o", output,
        )
        return output

    program = compile_c(
        ROOT / "tests/fixtures/onnx_tiled_attention_host.c", "program", f"-DQUERY_ROWS={rows}"
    )
    sessions = compile_c(ROOT / "libraries/udononnxruntime/src/udononnxruntime.c", "sessions")
    host = root / "host.bc"
    run(llvm_link, program, sessions, "-o", host)
    plan, capacity = root / "plan.json", root / "capacity.h"
    run(
        compiler, "--plan-host-buffer-capacity", host,
        "--base-mutable-handle-capacity", str(handles), "--capacity-header", capacity,
        "-o", plan,
    )
    runtime = [
        compile_c(
            ROOT / "lib/Runtime/OpenCL" / f"{name}.c", name,
            "-DUDONCL_AOT_ENABLE_BLAS=0", "-include", capacity,
        )
        for name in ("OpenCLAOT", "DeviceMemory")
    ]
    linked_runtime = root / "runtime.bc"
    run(llvm_link, *runtime, "-o", linked_runtime)
    linked, finalized, bundle = [root / stage for stage in ("linked", "finalized", "bundle")]
    run(
        compiler, "--emit-linked-artifact", "--host-llvm", host,
        "--host-library-llvm", linked_runtime, "--host-buffer-plan", plan,
        "--host-mlir", onnx_host, "--static-tensor-directory", tensors,
        "--device-llvm", harness.device_libraries(), "--device-texel-format=rgba32_float",
        "--device-work-budget=" + BUDGET, "--async-budget-mode=extern",
        "--async-device-work-accounting", "-o", linked,
    )
    run(compiler, "--finalize-artifact", linked / "artifact.mlir", "-o", finalized)
    run(compiler, "--export-unity-artifact", finalized / "artifact.mlir", "-o", bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assembly = (bundle / manifest["program"]["assembly"]).read_text(encoding="utf-8")
    lowered = (bundle / manifest["program"]["udon_async_ir"]).read_text(encoding="utf-8")
    assert manifest["program"]["async_commands"]["frame_budget_mode"] == "extern"
    assert "__udoncl_slice_device_cost" in assembly
    commands = re.findall(
        r"(?m)^[ \t]*%\w+ = vrc\.(dispatch|buffer_copy|buffer_fill|buffer_upload) "
        r"[^\n]*?vrc\.issued_device_work = (\d+) : i64",
        lowered,
    )
    launches = sum(kind == "dispatch" for kind, _ in commands)
    assert launches == len(manifest["dispatch_sites"]), (rows, launches)
    maximum_cost = max(int(cost) for _, cost in commands)
    assert 0 < maximum_cost <= DEVICE_BUDGET, (rows, maximum_cost)
    windows = {
        kernel["id"]: kernel for kernel in manifest["device"]["kernels"]
        if kernel["name"].startswith("udononnx_attention_window_")
    }
    assert windows, "Expected the tiled Host to use a window kernel"
    runtime_offsets = 0
    for identifier, kernel in windows.items():
        offset, = [argument for argument in kernel["args"] if argument["kind"] == "i32"]
        assert 0 == offset["minimum"] <= offset["maximum"], offset
        slots = [entry["slot"] for entry in manifest["dispatch_materials"] if entry["kernel_id"] == identifier]
        assert slots, (identifier, kernel)
        for slot in slots:
            match = re.search(
                rf"PUSH, {re.escape(slot)}\s+PUSH, __udoncl_material_arg_{offset['index']}\s+"
                r"PUSH, (\w+)\s+EXTERN, \"UnityEngineMaterial\.__SetInteger__",
                assembly,
            )
            assert match, (kernel, slot)
            if not match[1].startswith("__vrc_constant_") and offset["maximum"] > 0:
                runtime_offsets += 1
    assert runtime_offsets > 0, "The compiled tile loop has no runtime i32 window offset"
    assert len(manifest["dispatch_sites"]) == len(manifest["dispatch_materials"])
    types = {kernel["id"]: kernel for kernel in manifest["device"]["kernels"]}
    heavy = sorted(
        (tuple(kernel["global_size"]), tuple(argument["kind"] for argument in kernel["args"]))
        for site in manifest["dispatch_sites"]
        if (kernel := types[site["kernel_id"]])["name"].startswith("udononnx_attention_tile_")
    )
    assert heavy, "Expected the compiled Host to contain the repeated QK–Softmax–PV tile body"
    print(f"attention unity rows={rows} issue_sites={launches} maximum_device_cost={maximum_cost}")
    return len(manifest["dispatch_sites"]), heavy


def assert_runtime(harness, case, rows):
    model, host, tensors, _, _ = case
    case_name = f"query-{rows}"
    interpreted, kernels, _ = harness.load_library(host, tensors, case_name)
    session = Session(harness, case_name, interpreted, kernels)
    rng = numpy.random.default_rng(177)
    values = {
        "query": rng.normal(size=(1, rows, DEPTH)).astype(numpy.float32),
        "key": rng.normal(size=(1, DEPTH, KEYS)).astype(numpy.float32),
        "value": rng.normal(loc=0.08, size=(1, KEYS, DEPTH)).astype(numpy.float32),
    }
    for index, array in enumerate(values.values()):
        pointer = session.buffer(array.size, float_words(array.ravel()))
        assert session.bind(0, index, pointer) == 0
    result = session.buffer(rows * DEPTH)
    assert session.bind(1, 0, result) == 0
    start = len(session.lines)
    assert session.run() == 0
    commands = defaultdict(list)
    for line in session.lines[start:]:
        if line.startswith("dispatch "):
            _, name, _, *words = line.split()
            commands[name].append([int(word, 16) for word in words])

    predicted = list(range(0, rows * DEPTH, ROWS_PER_TILE * DEPTH))
    windows = [
        uploads
        for name, uploads in commands.items()
        if name.startswith("udononnx_attention_window_") and len(uploads) == len(predicted)
    ]
    assert any(list(column) == predicted for uploads in windows for column in zip(*uploads)), (
        "No retained window kernel received each query offset in order", rows, commands,
    )
    staged = session.save(result, rows * DEPTH, "result")
    session.execute()
    actual = numpy.asarray([as_float(word) for word in read_words(staged)], dtype=numpy.float32)
    expected, = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"]).run(None, values)
    numpy.testing.assert_allclose(actual.reshape(expected.shape), expected, rtol=2e-4, atol=2e-5)
    print(f"attention rows={rows} offsets={predicted} max_abs_error={numpy.max(numpy.abs(actual - expected.ravel())):.8g}")


def main():
    compiler, optimizer, frontend, runner, clang, llvm_link, parent = map(Path, sys.argv[1:])
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tiled-attention-", dir=parent) as scratch:
        root = Path(scratch)
        rows = [ROWS_PER_TILE * tiles for tiles in (8, 32)]
        cases = [build_host(optimizer, frontend, root, count) for count in rows]
        sites = [case[3] for case in cases]
        handles = [case[4] for case in cases]
        assert 0 < sites[0] <= sites[1] <= sites[0] + MAX_CARRY_GROWTH, (
            "static Host sites grow beyond the extra carry levels", rows, sites,
        )
        assert max(handles) <= min(handles) + MAX_CARRY_GROWTH, (
            "temporary buffer occupancy grows beyond the extra carry levels", rows, handles,
        )
        print(f"attention static_sites={sites} mutable_handles={handles}")
        harness = Harness(compiler, optimizer, frontend, runner, root, texel_format="rgba32_float")
        harness.environment["UDONCL_NATIVE_SHADER_CACHE"] = str(root / "shader-cache")
        harness.environment["UDONCL_NATIVE_LIBRARY_GPU"] = "1"
        (small_sites, small_heavy), (large_sites, large_heavy) = [
            build_unity(compiler, clang, llvm_link, harness, case, count)
            for case, count in zip(cases, rows)
        ]
        assert small_heavy == large_heavy, ("The heavy tile body was duplicated", small_heavy, large_heavy)
        assert 0 < small_sites <= large_sites <= small_sites + MAX_CARRY_GROWTH, (
            "Unity material sites grow beyond the extra carry levels", small_sites, large_sites,
        )
        for case, count in zip(cases, rows):
            assert_runtime(harness, case, count)


if __name__ == "__main__":
    main()
