"""Check one public in-place pointer and two ordered physical commands."""

import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp

from multi_output import compile_unity_artifact, run


def main():
    optimizer, *tools = sys.argv[1:]
    directory = Path(__file__).resolve().parent
    source = directory / "in_place.ttir"
    options = [
        "--vrc-lower-triton-to-gather=buffer-sizes=16 program-grid=1,1,1",
        "--canonicalize",
    ]
    device = run(optimizer, source, *options)
    assert "vrc.opencl_in_place" in device and "memref.store" in device, device
    proof = subprocess.run(
        [optimizer, "--vrc-prove-synthesized-gather-kernels", "-"],
        input=device, text=True, capture_output=True,
    )
    assert proof.returncode == 0, proof.stderr
    assert "vrc.gather_proven" in proof.stdout, proof.stdout

    shifted = source.read_text(encoding="utf-8").replace(
        "%7 = tt.load %6",
        "%shifted = tt.addptr %5, %2 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>\n"
        "    %7 = tt.load %shifted",
    )
    rejected = subprocess.run(
        [optimizer, *options, "-"], input=shifted, text=True, capture_output=True,
    )
    assert rejected.returncode != 0, rejected.stdout
    assert "in-place Triton requires unmasked same-address loads" in rejected.stderr

    if not tools:
        return
    compiler, clang, llvm_link, output, *renderer = tools
    root = directory.parents[1]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    kernel = output / "increment.mlir"
    kernel.write_text(device, encoding="utf-8")
    metadata = output / "launch.json"
    metadata.write_text(json.dumps({
        "schema_version": 1, "kernel": "increment", "grid": ["1", "1", "1"],
        "arguments": [{"name": "values", "type": "*fp32"}],
    }), encoding="utf-8")

    launcher = output / "launcher.mlir"
    run(compiler, "--emit-user-kernel-launcher", metadata,
        "--user-device-mlir", kernel, "-o", launcher)
    launch_ir = launcher.read_text(encoding="utf-8")
    assert launch_ir.count("llvm.call @clSetKernelArg") == 1, launch_ir
    assert launch_ir.count("llvm.call @clEnqueueNDRangeKernel") == 1, launch_ir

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
        host = compile_c(directory / "in_place_host.c", mode,
                         *(["-DIN_PLACE_TYPED"] if typed else []))
        headers = output / f"{mode}-headers"
        run(compiler, "--emit-opencl-user-kernels", host, "--user-device-mlir",
            kernel, *launcher_args, "-o", headers)
        dispatch = (headers / "udoncl_aot_user_dispatch.h").read_text(
            encoding="utf-8"
        )
        assert dispatch.count("return udoncl_finish_enqueue(") == 1, dispatch
        assert "CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY" in dispatch, dispatch

        opencl = compile_c(
            runtime / "OpenCLAOT.c", f"{mode}-opencl",
            "-DUDONCL_AOT_BUFFER_CAPACITY=1", "-DUDONCL_DEVICE_BUFFER_CAPACITY=1",
            "-include", headers / "udoncl_aot_user_kernels.h",
        )
        memory = compile_c(runtime / "DeviceMemory.c", f"{mode}-memory",
                           "-DUDONCL_DEVICE_BUFFER_CAPACITY=1")
        linked = output / f"{mode}-runtime.bc"
        run(llvm_link, opencl, memory, "-o", linked)
        bundle = Path(mkdtemp(prefix=f"{mode}-", dir=output)) / "bundle"
        result = compile_unity_artifact(
            compiler, bundle, "--host-llvm", host, "--host-library-llvm", linked,
            "--user-device-mlir", kernel, "--device-work-budget=device_cost=300",
            *launcher_args,
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        device = manifest["device"]
        assert [kernel["name"] for kernel in device["kernels"]] == ["increment"]
        allocations = [(buf["capacity_bytes"], buf.get("public_access"))
                       for buf in device["buffers"]]
        assert allocations == [(80, "inout"), (64, None)], allocations
        assert len(manifest["dispatch_sites"]) == 1, manifest["dispatch_sites"]
        assert manifest["dispatch_sites"][0]["resource_accesses"] == [
            "read", "write",
        ], manifest["dispatch_sites"]

        async_host = (bundle / "host.udon-async.mlir").read_text(encoding="utf-8")
        body = re.search(
            r"^  func.func private @__vrc_enqueue_user_\d+_1_increment.*?\n  }",
            async_host,
            re.MULTILINE | re.DOTALL,
        )[0]
        assert body.count("vrc.cooperative_checkpoint") == 1
        assert body.index("vrc.cooperative_checkpoint") < body.index("vrc.dispatch ")
        assert body.index("vrc.dispatch ") < body.index("vrc.buffer_copy ")
        assert body.index("vrc.buffer_copy ") < body.index("call @udoncl_finish_enqueue")
        if renderer:
            vertex = output / "fullscreen.hlsl"
            vertex.write_text(
                "float4 vert(uint id : SV_VertexID) : SV_Position "
                "{ return float4(id == 2 ? 3.0 : -1.0, "
                "id == 1 ? 3.0 : -1.0, 0, 1); }\n",
                encoding="utf-8",
            )
            fragment = bundle / f"kernels/kernel_{device['kernels'][0]['id']}.hlsl"
            print(run(*renderer, "--in-place", fragment, vertex), end="")


if __name__ == "__main__":
    main()
