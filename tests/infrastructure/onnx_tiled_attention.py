"""Check the exported Unity ABI of static tiled attention."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/native/onnx"))
from tiled_attention import write_model


ROWS_PER_TILE = 8
DEVICE_BUDGET = 2_000_000
BUDGET = f"device_cost={DEVICE_BUDGET},fragment_weight=16"


def run(*command):
    result = subprocess.run(command, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, (command, result.stdout, result.stderr)
    return result.stdout


def build_host(frontend, root, rows):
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
    handles = json.loads(metadata.read_text(encoding="utf-8"))["mutable_handle_capacity"]
    return host, tensors, handles


def build_unity(compiler, clang, llvm_link, device, output, case, rows):
    onnx_host, tensors, handles = case
    root = output / f"unity-{rows}"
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
        ROOT / "tests/infrastructure/fixtures/onnx_tiled_attention_host.c", "program", f"-DQUERY_ROWS={rows}"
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
        "--device-llvm", device, "--device-texel-format=rgba32_float",
        "--device-work-budget=" + BUDGET, "--async-budget-mode=extern",
        "--async-device-work-accounting", "-o", linked,
    )
    run(compiler, "--finalize-artifact", linked / "artifact.mlir", "-o", finalized)
    run(compiler, "--export-unity-artifact", finalized / "artifact.mlir", "-o", bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["program"]["async_commands"]["frame_budget_mode"] == "extern"
    windows = {
        kernel["id"]: kernel for kernel in manifest["device"]["kernels"]
        if kernel["name"].startswith("udononnx_attention_window_")
    }
    assert windows, "Expected the tiled Host to use a window kernel"
    for identifier, kernel in windows.items():
        offset, = [argument for argument in kernel["args"] if argument["kind"] == "i32"]
        assert 0 == offset["minimum"] <= offset["maximum"], offset
        slots = [entry["slot"] for entry in manifest["dispatch_materials"] if entry["kernel_id"] == identifier]
        assert slots, (identifier, kernel)
    assert len(manifest["dispatch_sites"]) == len(manifest["dispatch_materials"])


def main():
    compiler, frontend, device, clang, llvm_link, parent = map(Path, sys.argv[1:])
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tiled-attention-", dir=parent) as scratch:
        root = Path(scratch)
        for tiles in (8, 32):
            rows = ROWS_PER_TILE * tiles
            case = build_host(frontend, root, rows)
            build_unity(compiler, clang, llvm_link, device, root, case, rows)


if __name__ == "__main__":
    main()
