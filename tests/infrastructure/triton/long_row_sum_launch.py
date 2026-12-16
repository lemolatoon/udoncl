"""Check the named Host launch for a split Triton row sum."""

import json
from pathlib import Path
import shutil
import sys

from fragment_execution import run as execute


def build_sdk(compiler, optimizer, output, ninja, package, clang, llvm_link):
    source = output / "sdk-consumer"
    source.mkdir(exist_ok=True)
    fixtures = Path(__file__).resolve().parent
    for name in ("long_row_sum.ttir", "long_row_sum_host.c"):
        shutil.copyfile(fixtures / name, source / name)
    shutil.copyfile(output / "launch.json", source / "launch.json")
    (source / "CMakeLists.txt").write_text("""
cmake_minimum_required(VERSION 3.30)
project(long_row_sum_artifact LANGUAGES NONE)
find_package(UdonCL 0.1 REQUIRED CONFIG)
udoncl_add_triton_library(long_row_sum
  TTIR long_row_sum.ttir LAUNCH_METADATA launch.json BUFFER_SIZES 24579 3)
udoncl_add_host_library(long_row_sum_host long_row_sum_host.c)
udoncl_add_unity_library(long_row_sum_artifact
  LIBRARIES long_row_sum HOST_LIBRARIES long_row_sum_host UdonCL::OpenCLRuntime
  OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/artifact")
udoncl_add_unity_library(long_row_sum_budget_artifact
  LIBRARIES long_row_sum HOST_LIBRARIES long_row_sum_host UdonCL::OpenCLRuntime
  DEVICE_WORK_BUDGET device_cost=17000 fragment_weight=256
  OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/budget-artifact")
""", encoding="utf-8")
    build = output / "sdk-build"
    execute(["cmake", "-S", source, "-B", build, "-G", "Ninja",
             f"-DCMAKE_MAKE_PROGRAM={ninja}", f"-DUdonCL_DIR={package}",
             f"-DUDONCLC_EXECUTABLE={compiler}", f"-DUDONCL_OPT_EXECUTABLE={optimizer}",
             f"-DUDONCL_CLANG_EXECUTABLE={clang}", f"-DUDONCL_LLVM_LINK_EXECUTABLE={llvm_link}"])
    execute(["cmake", "--build", build, "--target", "long_row_sum_artifact",
             "long_row_sum_budget_artifact"])
    manifest = json.loads((build / "artifact/manifest.json").read_text(encoding="utf-8"))
    device = manifest["device"]
    names = {kernel["name"]: kernel for kernel in device["kernels"]}
    partial = names["long_row_sum__udoncl_partial"]
    complete = names["long_row_sum__udoncl_complete"]
    assert partial["global_size"] == [3, 2, 1], partial
    assert complete["global_size"] == [3, 1, 1], complete
    assert {site["kernel_id"] for site in manifest["dispatch_sites"]} == {
        partial["id"], complete["id"],
    }, manifest["dispatch_sites"]
    assert {buffer.get("public_access") for buffer in device["buffers"]} == {
        "input", "output", None,
    }, device["buffers"]
    budget = json.loads((build / "budget-artifact/manifest.json").read_text(encoding="utf-8"))
    device = budget["device"]
    names = {kernel["name"] for kernel in device["kernels"]}
    assert names == {"long_row_sum__udoncl_complete"} | {
        f"long_row_sum__udoncl_partial_{bank}" for bank in range(4)
    }, names
    assert {buffer.get("public_access") for buffer in device["buffers"]} == {
        "input", "output", None,
    }, device["buffers"]


def main():
    compiler, optimizer, output, *sdk = (Path(value).resolve() for value in sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("long_row_sum.ttir")
    lowered = output / "long-row-sum.mlir"
    execute([optimizer, source,
             "--vrc-lower-triton-to-gather=buffer-sizes=24579,3 program-grid=3,1,1",
             "--canonicalize", "-o", lowered])
    metadata = output / "launch.json"
    description = {
        "schema_version": 1, "kernel": "long_row_sum", "grid": ["3", "1", "1"],
        "arguments": [{"type": kind} for kind in ("*fp32", "*fp32", "i32")],
    }
    metadata.write_text(json.dumps(description), encoding="utf-8")
    launcher = output / "launcher.mlir"
    command = [compiler, "--emit-user-kernel-launcher", metadata,
               "--user-device-mlir", lowered, "-o", launcher]
    execute(command)
    if sdk:
        build_sdk(compiler, optimizer, output, *sdk)
    description["grid"] = ["3", "2", "1"]
    metadata.write_text(json.dumps(description), encoding="utf-8")
    result = execute(command, expected=1)
    assert "verified logical Triton program grid" in result.stderr, result.stderr


if __name__ == "__main__":
    main()
