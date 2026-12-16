"""Declare the user OpenCL C kernels a Host C launches through the runtime.

`udonclc --emit-opencl-user-kernels host --device-llvm device -o dir` writes
the two headers the OpenCL AOT runtime is compiled with: every kernel the
Host creates by a constant name that the Device libraries define and no UdonCL
library provides gets an id from 1024 in name order and an enqueue entry
point. A Host that creates only library kernels gets an empty header, which
leaves the runtime unchanged, and a kernel whose arguments Udon cannot bind
fails with its name.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infrastructure"))
from unity_artifact import compile_unity_artifact

compiler, clang, llvm_link, output = sys.argv[1:]
output = Path(output).resolve()
root = Path(__file__).resolve().parents[2]
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)


def run(command, expected=0):
    result = subprocess.run(
        [str(value) for value in command], text=True, capture_output=True,
        timeout=300,
    )
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result


def compile_source(name, language, text, *extra_flags):
    source = output / f"{name}.{'c' if language == 'c' else 'cl'}"
    source.write_text(text, encoding="utf-8", newline="\n")
    module = output / f"{name}.ll"
    flags = (
        ["-x", "c", "-std=c11", "-nostdlibinc", "-O1", "-fno-inline",
         "-fno-discard-value-names"]
        if language == "c"
        else ["-x", "cl", "-cl-std=CL1.2", "-cl-kernel-arg-info", "-O0",
              "-Xclang", "-disable-O0-optnone"]
    )
    run([clang, "-target", "spir-unknown-unknown", *flags, "-fomit-frame-pointer",
         "-ffp-contract=off", *extra_flags, "-S", "-emit-llvm",
         source, "-o", module])
    return module


def host(*names):
    calls = "\n".join(
        f'  kernels[{index}] = clCreateKernel(program, "{name}", 0);'
        for index, name in enumerate(names)
    )
    return compile_source(
        "host_" + "_".join(names),
        "c",
        "typedef struct _cl_program *cl_program;\n"
        "typedef struct _cl_kernel *cl_kernel;\n"
        "cl_kernel clCreateKernel(cl_program, const char *, int *);\n"
        f"cl_kernel kernels[{len(names)}];\n"
        "void create(cl_program program) {\n" + calls + "\n}\n",
    )


device = compile_source(
    "device",
    "cl",
    "__kernel void user_copy(__global const float *input,\n"
    "                        __global float *output, int n, float scale) {\n"
    "  uint gid = (uint)get_global_id(0);\n"
    "  output[gid] = gid < (uint)n ? scale * input[gid] : 0.0f;\n"
    "}\n"
    "__kernel void user_fill(__global float *output, float value) {\n"
    "  output[get_global_id(0)] = value;\n"
    "}\n"
    "__kernel void user_scalar_first(float value, __global float *output) {\n"
    "  output[get_global_id(0)] = value;\n"
    "}\n"
    "__kernel void udonblas_sgemm(__global const float *input,\n"
    "                             __global float *output) {\n"
    "  output[get_global_id(0)] = input[get_global_id(0)];\n"
    "}\n",
)


def declare(name, host_module, expected=0):
    directory = output / name
    result = run(
        [compiler, "--emit-opencl-user-kernels", host_module, "--device-llvm",
         device, "-o", directory],
        expected,
    )
    return directory, result


# User kernels, in name order from 1024; the library kernel and a name no
# Device library defines stay with the runtime.
directory, _ = declare(
    "users", host("user_fill", "udonblas_sgemm", "missing", "user_copy")
)
declarations = (directory / "udoncl_aot_user_kernels.h").read_text(encoding="utf-8")
dispatch = (directory / "udoncl_aot_user_dispatch.h").read_text(encoding="utf-8")
assert "#define UDONCL_AOT_USER_KERNEL_COUNT 2" in declarations, declarations
# The Device libraries define a UdonBLAS kernel, so the BLAS dispatch path
# stays; the other libraries' paths are left out.
assert "UDONCL_AOT_ENABLE_BLAS" not in declarations, declarations
for disabled in ["DNN", "ONNX"]:
    assert f"#define UDONCL_AOT_ENABLE_{disabled} 0" in declarations, declarations
for expected in [
    'if (udoncl_string_equal(name, "user_copy"))\n    return 1024;',
    'if (udoncl_string_equal(name, "user_fill"))\n    return 1025;',
    "extern cl_int __vrc_opencl_dispatch_user_1024_2_user_copy(cl_uint, "
    "cl_uint, cl_int, cl_float);",
    "extern cl_int __vrc_opencl_dispatch_user_1025_1_user_fill(cl_uint, "
    "cl_float);",
    "cl_int __vrc_enqueue_user_1024_2_user_copy(cl_command_queue queue, "
    "cl_mem buffer0, cl_mem buffer1, cl_int scalar2, cl_float scalar3, "
    "cl_uint wait_count, const cl_event *wait_list, cl_event *event) {",
    "UDONCL_RETURN_IF_READ_WRITE_ALIAS(buffer1, buffer0);",
    "if (udoncl_prepare_resources(buffer0, 0, 0) != CL_SUCCESS)",
]:
    assert expected in dispatch, (expected, dispatch)
assert "udonblas_sgemm" not in dispatch and "missing" not in dispatch, dispatch

# Only library kernels: an empty declaration header.
directory, _ = declare("library", host("udonblas_sgemm"))
declarations = (directory / "udoncl_aot_user_kernels.h").read_text(encoding="utf-8")
assert "#define" not in declarations, declarations

# A scalar before a buffer cannot be bound to a Udon dispatch.
_, failure = declare("scalar-first", host("user_scalar_first"), expected=1)
assert (
    "OpenCL kernel user_scalar_first argument 1 cannot be dispatched on Udon: "
    "a kernel takes its __global buffers (inputs, then the output) followed "
    "by int, uint or float scalars"
) in failure.stderr, failure.stderr

# Host C names a gathered kernel whose implementation is an MLIR GPU module.
# The registry allocates its ID in the same order as OpenCL C kernels.
mlir_source = Path(__file__).with_name("opencl_user_device.mlir")
directory = output / "mixed-users"
run([compiler, "--emit-opencl-user-kernels", host("user_copy", "mlir_scale"),
     "--device-llvm", device, "--user-device-mlir", mlir_source, "-o", directory])
declarations = (directory / "udoncl_aot_user_kernels.h").read_text(encoding="utf-8")
dispatch = (directory / "udoncl_aot_user_dispatch.h").read_text(encoding="utf-8")
assert "#define UDONCL_AOT_USER_KERNEL_COUNT 2" in declarations, declarations
assert 'if (udoncl_string_equal(name, "mlir_scale"))\n    return 1024;' in dispatch
assert 'if (udoncl_string_equal(name, "user_copy"))\n    return 1025;' in dispatch
assert "__vrc_opencl_dispatch_user_1024_2_mlir_scale(cl_uint, cl_uint, cl_float)" in dispatch
assert "udoncl_mem_bytes(buffer0) < 128" in dispatch
assert "udoncl_mem_physical_token(buffer0) == udoncl_mem_physical_token(buffer1)" in dispatch

invalid = output / "unproven.mlir"
invalid.write_text(mlir_source.read_text().replace(
    "%value = memref.load %input[%index]",
    "%bad = arith.constant 32 : index\n      %value = memref.load %input[%bad]"))
result = run([compiler, "--emit-opencl-user-kernels", host("mlir_scale"),
              "--user-device-mlir", invalid, "-o", output / "unproven"], expected=1)
assert "is not proven in bounds" in result.stderr, result.stderr

result = run([compiler, "--emit-opencl-user-kernels", host("mlir_scale"),
              "--user-device-mlir", mlir_source, "--user-device-mlir", mlir_source,
              "-o", output / "duplicate"], expected=1)
assert "duplicate named Device kernel 'mlir_scale'" in result.stderr, result.stderr

# Link the same MLIR kernel into a Unity artifact and dispatch it after a
# source OpenCL kernel, taking its input from that kernel's output.
fixture = root / "tests/infrastructure/opencl_user_kernel"
includes = ["-I", root / "include", "-I", root / "third_party/OpenCL-Headers"]
host_text = (fixture / "host.c").read_text().replace("user_scale", "mlir_scale")
app = compile_source("mixed_host", "c", host_text, *includes)
library = compile_source("mixed_device", "cl", (fixture / "kernels.cl").read_text())
headers = output / "mixed-runtime-headers"
run([compiler, "--emit-opencl-user-kernels", app, "--device-llvm", library,
     "--user-device-mlir", mlir_source, "-o", headers])
runtime = root / "lib/Runtime/OpenCL"
runtime_flags = [*includes, "-DUDONCL_AOT_BUFFER_CAPACITY=4",
                 "-DUDONCL_DEVICE_BUFFER_CAPACITY=4"]
opencl = compile_source("opencl_aot", "c", (runtime / "OpenCLAOT.c").read_text(),
                       *runtime_flags, "-include", headers / "udoncl_aot_user_kernels.h")
memory = compile_source("device_memory", "c", (runtime / "DeviceMemory.c").read_text(),
                       *runtime_flags)
linked_runtime = output / "runtime.bc"
run([llvm_link, opencl, memory, "-o", linked_runtime])
bundle = output / "mixed-bundle"
result = compile_unity_artifact(
    compiler, bundle, "--host-llvm", app, "--host-library-llvm", linked_runtime,
    "--device-llvm", library, "--user-device-mlir", mlir_source,
)
assert result.returncode == 0, (result.stdout, result.stderr)
manifest = json.loads((bundle / "manifest.json").read_text())
kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
assert set(kernels) == {"mlir_scale", "user_saxpy"}, kernels
assert kernels["mlir_scale"]["id"] == 1024
assert kernels["mlir_scale"]["global_size"] == [32, 1, 1]
assert {site["kernel_id"] for site in manifest["dispatch_sites"]} == {1024, 1025}
assert (bundle / kernels["mlir_scale"]["shader"]).is_file()

wrong_grid = compile_source("wrong_grid", "c", host_text.replace(
    "size_t global = USER_WORDS;", "size_t global = USER_WORDS / 2;"), *includes)
result = compile_unity_artifact(
    compiler, output / "wrong-grid-bundle", "--host-llvm", wrong_grid,
    "--host-library-llvm", linked_runtime, "--device-llvm", library,
    "--user-device-mlir", mlir_source,
)
assert result.returncode != 0
assert "mlir_scale disagrees with its known_grid_size" in result.stderr, result.stderr

short_input = output / "short-input.mlir"
short_input.write_text(mlir_source.read_text().replace(
    "%input: memref<32xf32>", "%input: memref<64xf32>").replace(
    "memref.load %input[%index] : memref<32xf32>",
    "memref.load %input[%index] : memref<64xf32>"), encoding="utf-8")
result = compile_unity_artifact(
    compiler, output / "short-input-bundle", "--host-llvm", app,
    "--host-library-llvm", linked_runtime, "--device-llvm", library,
    "--user-device-mlir", short_input,
)
assert result.returncode != 0
assert "requires 256 bytes in buffer argument 0" in result.stderr, result.stderr

# The external C ABI can also be implemented by linked LLVM-dialect MLIR. No
# Host C declaration or call mentions the kernel's OpenCL lookup name directly.
launch = output / "launch.json"
metadata = {"schema_version": 1, "kernel": "mlir_scale", "num_warps": 4,
            "grid": ["4", "1", "1"], "arguments": [
                {"name": "input", "type": "*fp32"},
                {"name": "output", "type": "*fp32"},
                {"name": "factor", "type": "fp32"},
            ]}
launch.write_text(json.dumps(metadata), encoding="utf-8")
launcher = output / "launcher.mlir"
run([compiler, "--emit-user-kernel-launcher", launch,
     "--user-device-mlir", mlir_source, "-o", launcher])
launcher_text = launcher.read_text(encoding="utf-8")
assert "llvm.func @mlir_scale_launch" in launcher_text
assert "llvm.call @clCreateKernel" in launcher_text
assert "llvm.call @clEnqueueNDRangeKernel" in launcher_text
assert "llvm.call @clReleaseKernel" in launcher_text

for invalid_fields, diagnostic in (
    ({"schema_version": 2}, "expected version 1 Triton launch metadata"),
    ({"kernel": "missing"}, "no verified named Device kernel 'missing'"),
    ({"arguments": metadata["arguments"][:-1]}, "kernel argument count disagrees"),
    ({"arguments": [*metadata["arguments"][:-1], {"type": "i32"}]},
     "kernel argument type disagrees"),
):
    invalid_metadata = output / "invalid-launch.json"
    invalid_metadata.write_text(json.dumps({**metadata, **invalid_fields}), encoding="utf-8")
    rejected_launcher = output / "invalid-launcher.mlir"
    result = run([compiler, "--emit-user-kernel-launcher", invalid_metadata,
                  "--user-device-mlir", mlir_source, "-o", rejected_launcher], expected=1)
    assert diagnostic in result.stderr and not rejected_launcher.exists(), result.stderr

start = host_text.index('  scale = clCreateKernel(program, "mlir_scale", 0);')
end = host_text.index("  (void)clEnqueueReadBuffer", start)
typed_host = host_text[:start] + "  (void)mlir_scale_launch(program, queue, sum, scaled, factor);\n" + host_text[end:]
typed_host = typed_host.replace("  (void)clReleaseKernel(scale);\n", "")
typed_host = typed_host.replace("#define USER_WORDS 32", """#define USER_WORDS 32
extern cl_int mlir_scale_launch(cl_program, cl_command_queue, cl_mem, cl_mem, float);""")
typed_app = compile_source("typed_mixed_host", "c", typed_host, *includes)
typed_headers = output / "typed-mixed-runtime-headers"
run([compiler, "--emit-opencl-user-kernels", typed_app, "--device-llvm", library,
     "--user-device-mlir", mlir_source, "--host-link-library", launcher, "-o", typed_headers])
assert (typed_headers / "udoncl_aot_user_dispatch.h").read_bytes() == (
    headers / "udoncl_aot_user_dispatch.h").read_bytes()
typed_bundle = output / "typed-mixed-bundle"
result = compile_unity_artifact(
    compiler, typed_bundle, "--host-llvm", typed_app, "--host-library-llvm", linked_runtime,
    "--device-llvm", library, "--user-device-mlir", mlir_source, "--host-link-library", launcher,
)
assert result.returncode == 0, (result.stdout, result.stderr)
typed_manifest = json.loads((typed_bundle / "manifest.json").read_text())
assert typed_manifest["device"] == manifest["device"]

metadata["grid"][0] = "8"
launch.write_text(json.dumps(metadata), encoding="utf-8")
result = run([compiler, "--emit-user-kernel-launcher", launch, "--user-device-mlir", mlir_source,
              "-o", output / "wrong-launcher.mlir"], expected=1)
assert "logical Triton program grid" in result.stderr, result.stderr

dynamic_source = output / "dynamic-kernel.mlir"
dynamic_text = mlir_source.read_text().replace("%factor: f32)", "%factor: f32, %n: i32)")
dynamic_source.write_text(dynamic_text.replace(
    "vrc.triton_program_grid =", """vrc.triton_program_size = 8 : i32,
      vrc.triton_program_count_arg = 3 : i32,
      vrc.argument_bounds = [{index = 3 : i32, min = 0 : i32, max = 32 : i32}],
      vrc.triton_program_grid ="""), encoding="utf-8")
metadata["arguments"].append({"name": "n", "type": "i32"})
for expression in ["arg3 / 8 + (arg3 % 8 != 0)", "(arg3 + 7) / 8"]:
    metadata["grid"][0] = expression
    launch.write_text(json.dumps(metadata), encoding="utf-8")
    run([compiler, "--emit-user-kernel-launcher", launch, "--user-device-mlir", dynamic_source,
         "-o", output / "dynamic-launcher.mlir"])
metadata["grid"][0] = "arg3 / 9 + (arg3 % 9 != 0)"
launch.write_text(json.dumps(metadata), encoding="utf-8")
result = run([compiler, "--emit-user-kernel-launcher", launch, "--user-device-mlir", dynamic_source,
              "-o", output / "wrong-dynamic-launcher.mlir"], expected=1)
assert "logical Triton program grid" in result.stderr, result.stderr

print("opencl_user_kernels=ok")
