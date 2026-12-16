"""Compile independent Triton outputs behind a single OpenCL launch."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from unity_artifact import compile_unity_artifact


def run(*command):
    result = subprocess.run(
        [str(arg) for arg in command], text=True, capture_output=True
    )
    assert result.returncode == 0, (result.args, result.stdout, result.stderr)
    return result.stdout


def main():
    optimizer, *tools = sys.argv[1:]
    directory = Path(__file__).resolve().parent
    device = run(
        optimizer, directory / "dual_output.ttir",
        "--vrc-lower-triton-to-gather=buffer-sizes=16,16,16 program-grid=1,1,1",
        "--canonicalize",
    )
    # Re-prove the private parts both in direct IR and in the regular driver.
    proof = subprocess.run(
        [optimizer, "--vrc-prove-synthesized-gather-kernels", "-"],
        input=device, text=True, capture_output=True,
    )
    assert proof.returncode == 0, proof.stderr
    assert proof.stdout.count("vrc.gather_proven") == 2, proof.stdout
    assert proof.stdout.count("memref.store") == 2, proof.stdout
    assert "vrc.opencl_entry" in proof.stdout, proof.stdout
    if not tools:
        return

    compiler, clang, llvm_link, output, *renderer = tools
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        check_host_launches(device, directory, compiler, clang, llvm_link,
                            Path(scratch), renderer)


def check_host_launches(device, directory, compiler, clang, llvm_link, output, renderer):
    root = directory.parents[1]
    kernel = output / "dual_output.mlir"
    kernel.write_text(device, encoding="utf-8")
    metadata = output / "launch.json"
    metadata.write_text(json.dumps({
        "schema_version": 1, "kernel": "dual_output", "grid": ["1", "1", "1"],
        "arguments": [{"name": name, "type": "*fp32"}
                      for name in ("source", "plus", "twice")],
    }), encoding="utf-8")
    launcher = output / "launcher.mlir"
    run(compiler, "--emit-user-kernel-launcher", metadata,
        "--user-device-mlir", kernel, "-o", launcher)
    assert launcher.read_text(encoding="utf-8").count(
        "llvm.call @clEnqueueNDRangeKernel"
    ) == 1

    def compile_c(source, name, *flags):
        target = output / f"{name}.bc"
        run(clang, "-target", "spir-unknown-unknown", "-std=c11", "-nostdlibinc",
            "-O1", "-fno-inline", "-fomit-frame-pointer", "-ffp-contract=off",
            "-I", root / "include", "-I", root / "third_party/OpenCL-Headers",
            *flags, "-c", "-emit-llvm", source, "-o", target)
        return target

    runtime = root / "lib/Runtime/OpenCL"
    for typed in (False, True):
        mode = "typed" if typed else "ordinary"
        launcher_args = ["--host-link-library", launcher] if typed else []
        host = compile_c(directory / "dual_output_host.c", mode,
                         *(["-DDUAL_TYPED"] if typed else []))
        headers = output / f"{mode}-headers"
        run(compiler, "--emit-opencl-user-kernels", host,
            "--user-device-mlir", kernel, *launcher_args, "-o", headers)
        dispatch = (headers / "udoncl_aot_user_dispatch.h").read_text(
            encoding="utf-8"
        )
        assert dispatch.count("return udoncl_finish_enqueue(") == 1, dispatch
        for index in range(3):
            assert f"udoncl_pending_resource_add(buffer{index})" in dispatch

        opencl = compile_c(
            runtime / "OpenCLAOT.c", f"{mode}-opencl",
            "-DUDONCL_AOT_BUFFER_CAPACITY=3", "-DUDONCL_DEVICE_BUFFER_CAPACITY=3",
            "-include", headers / "udoncl_aot_user_kernels.h",
        )
        memory = compile_c(runtime / "DeviceMemory.c", f"{mode}-memory",
                           "-DUDONCL_DEVICE_BUFFER_CAPACITY=3")
        linked = output / f"{mode}-runtime.bc"
        run(llvm_link, opencl, memory, "-o", linked)
        bundle = output / f"{mode}-bundle"
        result = compile_unity_artifact(
            compiler, bundle, "--host-llvm", host,
            "--host-library-llvm", linked, "--user-device-mlir", kernel,
            "--device-work-budget=device_cost=300", *launcher_args,
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        device_kernels = manifest["device"]["kernels"]
        assert [kernel["name"] for kernel in device_kernels] == [
            "dual_output__udoncl_output_0", "dual_output__udoncl_output_1",
        ], device_kernels
        assert {site["kernel_id"] for site in manifest["dispatch_sites"]} == {
            kernel["id"] for kernel in device_kernels
        }
        assert {b.get("public_access") for b in manifest["device"]["buffers"]} == {
            "input", "output",
        }, manifest["device"]["buffers"]


        async_host = (bundle / "host.udon-async.mlir").read_text(
            encoding="utf-8"
        )
        assert "vrc.device_work_static_cost = {commands = 2 : i64, device = 544" in async_host
        enqueue = re.search(
            r"^  func.func private @__vrc_enqueue_user_\d+_3_dual_output[^\n]*",
            async_host,
            re.MULTILINE,
        )
        assert enqueue, async_host[-2000:]
        body = async_host[enqueue.end():async_host.index("\n  }", enqueue.end())]
        assert body.count("vrc.cooperative_checkpoint") == 1
        assert body.index("vrc.cooperative_checkpoint") < body.index("vrc.dispatch ")
        if renderer:
            vertex = output / "fullscreen.hlsl"
            vertex.write_text(
                "float4 vert(uint id : SV_VertexID) : SV_Position "
                "{ return float4(id == 2 ? 3.0 : -1.0, "
                "id == 1 ? 3.0 : -1.0, 0, 1); }\n",
                encoding="utf-8",
            )
            fragments = [bundle / f"kernels/kernel_{kernel['id']}.hlsl"
                         for kernel in device_kernels]
            print(run(*renderer, *fragments, vertex), end="")


if __name__ == "__main__":
    main()
