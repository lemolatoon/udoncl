"""Build a Unity library bundle whose Host module carries a synthesized kernel.

The Host MLIR holds the hand-written rotary gather kernel next to a dispatch
declaration that names it, and also dispatches the UdonDNN large OpTensor
library kernel, whose entry udonclc derives from the dispatch site. The Host
names its program and export in the module and its Device buffers are
compiler-assigned textures, so no config is needed. The compiler must assign
the synthesized kernel an id of its own, prove it, emit its shader and
manifest entry like a library kernel, and bind its dispatch site to that
kernel's material without anything being keyed on its name. A declaration
that disagrees with the kernel and a kernel that cannot be proven must fail
the build.
"""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infrastructure"))
from unity_artifact import compile_unity_artifact

compiler, clang, output = sys.argv[1:]
output = Path(output).resolve()
output.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[2]

LIBRARY_ID = 234
WORDS = 131072
GRID = [8192, 16, 1]


def run(command, expected=0):
    result = subprocess.run(
        [str(value) for value in command],
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result


device_ir = output / "large-pointwise.ll"
run(
    [
        clang,
        "-target",
        "spir-unknown-unknown",
        "-x",
        "cl",
        "-cl-std=CL1.2",
        "-cl-kernel-arg-info",
        "-O0",
        "-Xclang",
        "-disable-O0-optnone",
        "-fomit-frame-pointer",
        "-ffp-contract=off",
        "-S",
        "-emit-llvm",
        root / "libraries/udondnn/device/large_pointwise.cl",
        "-o",
        device_ir,
    ]
)

kernel_source = (root / "tests/boundary/synthesized_rotary.mlir").read_text(
    encoding="utf-8"
)
host_source = (root / "tests/boundary/unity_synthesized_dispatch.mlir").read_text(
    encoding="utf-8"
)


def build(
    name,
    kernel=kernel_source,
    host=host_source,
    library=True,
    expected=0,
    frontend=(),
):
    host_path = output / f"{name}.mlir"
    host_path.write_text(
        'module attributes {udoncl.program = "synthesized_dispatch"} {\n'
        + kernel
        + host
        + "}\n",
        encoding="utf-8",
        newline="\n",
    )
    bundle = output / name
    if bundle.exists():
        shutil.rmtree(bundle)
    result = compile_unity_artifact(
        compiler, bundle, "--host-mlir", host_path,
        *(["--device-llvm", device_ir] if library else []),
        *frontend,
    )
    assert result.returncode == expected, (result.args, result.stdout, result.stderr)
    return bundle, result


# The kernel also declares its cost: live fragments load x twice and cos and
# sin once, and only the first `count` fragments are live.
cost = "vrc.fragment_cost = {active = [{index = 4, max = 256}], loads = 4}, "
assert kernel_source.count("vrc.profile = ") == 1
bundle, _ = build(
    "bundle", kernel_source.replace("vrc.profile = ", cost + "vrc.profile = ")
)
manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
assert manifest["artifact_stage"] == "unity-udoncl-library"

# The synthesized kernel is an ordinary Device kernel with a compiler-assigned
# id that cannot collide with a library kernel.
kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
assert set(kernels) == {"udondnn_large_op_tensor", "synthesized_rotary"}, kernels
assert kernels["udondnn_large_op_tensor"]["id"] == LIBRARY_ID
synthesized = kernels["synthesized_rotary"]
synthesized_id = synthesized["id"]
assert synthesized_id == 4096, synthesized_id
assert synthesized["global_size"] == GRID
assert [argument["access"] for argument in synthesized["args"][:4]] == [
    "read",
    "read",
    "read",
    "write",
]
assert len(synthesized["args"]) == 5
assert synthesized["descriptor"]["scalar_payload_bytes"] == 4
assert synthesized["shader"] == f"kernels/kernel_{synthesized_id}.shader"
shader = (bundle / synthesized["shader"]).read_text(encoding="utf-8")
for expected in [
    '_VRC_Input ("Input 0", 2D)',
    '_VRC_Input1 ("Input 1", 2D)',
    '_VRC_Input2 ("Input 2", 2D)',
    '_VRC_Arg4 ("Arg4", Integer)',
]:
    assert expected in shader, (expected, shader)
assert "_VRC_Input3" not in shader and "_VRC_Arg3" not in shader
hlsl = (bundle / f"kernels/kernel_{synthesized_id}.hlsl").read_text(encoding="utf-8")
assert len(re.findall(r"\.Load\(", hlsl)) == 4, hlsl
assert (bundle / f"kernels/kernel_{LIBRARY_ID}.shader").is_file()

# Its dispatch site is bound by id like the library site next to it.
sites = {site["kernel_id"]: site for site in manifest["dispatch_sites"]}
assert set(sites) == {LIBRARY_ID, synthesized_id}, sites
site = sites[synthesized_id]
assert site["resource_accesses"] == ["read", "read", "read", "write"], site
assert site["function"] == "rotate" and site["resources"] == 4, site

assembly = (bundle / "host.uasm").read_text(encoding="utf-8")
# Each dispatch site Blits through its own exported material.
materials = {item["kernel_id"]: item["slot"] for item in manifest["dispatch_materials"]}
assert set(materials) == {LIBRARY_ID, synthesized_id}, materials
for slot in materials.values():
    assert f".export {slot}" in assembly, slot
assert "__udoncl_kernel_material_" not in assembly
material = materials[synthesized_id]
# Everything between the first use of the site's material and its Blit
# binds that kernel: three input textures and the i32 count. Every argument
# of the site is fixed (statically planned buffers and a constant count), so
# only the first dispatch through the material binds them.
binding = assembly[assembly.index(f"PUSH, {material}") :]
binding = binding[: binding.index("VRCSDKBaseVRCGraphics.__Blit__")]
strings = dict(
    re.findall(r'^\s*(\S+): %SystemString, "([^"]*)"', assembly, re.MULTILINE)
)
pushed = re.findall(r"PUSH, (\S+)", binding)
bound = [strings[name] for name in pushed if name in strings]
assert sorted(bound) == ["_VRC_Arg4", "_VRC_Input", "_VRC_Input1", "_VRC_Input2"], bound
assert binding.count("__SetTexture__SystemString_UnityEngineTexture__") == 3, binding
assert binding.count("__SetInteger__SystemString_SystemInt32__") == 1, binding

# The dispatch carries the kernel's declared cost for the Device work
# scheduler, and nothing of the carrier is left in the Host.
host_ir = (bundle / "host.async-runtime.mlir").read_text(encoding="utf-8")
dispatches = re.findall(r"= vrc\.dispatch .*", host_ir)
assert len(dispatches) == 2, dispatches
costed = [line for line in dispatches if "vrc.fragment_cost" in line]
assert len(costed) == 1 and f"kernel_id = {synthesized_id} : i32" in costed[0], costed
assert (
    "vrc.fragment_cost = {active = [{index = 4 : i64, max = 256 : i64}], "
    "loads = 4 : i64}" in costed[0]
), costed
assert "__vrc_opencl_dispatch_rotary" not in assembly + host_ir
assert "gpu.module" not in host_ir and "vrc.synthesized" not in host_ir

# A declaration must repeat the kernel's argument list.
_, mismatch = build(
    "mismatch",
    host=host_source.replace(
        "@__vrc_opencl_dispatch_rotary(i32, i32, i32, i32, i32) -> i32 attributes",
        "@__vrc_opencl_dispatch_rotary(i32, i32, i32, i32, f32) -> i32 attributes",
    )
    .replace(
        "(%x, %cos, %sin, %out, %count) : (i32, i32, i32, i32, i32)",
        "(%x, %cos, %sin, %out, %alpha) : (i32, i32, i32, i32, f32)",
    ),
    expected=1,
)
assert (
    "vrc.synthesized_dispatch declaration does not match kernel "
    "@synthesized_rotary: argument 4 must be 'i32' but is 'f32'" in mismatch.stderr
), mismatch.stderr

# A kernel whose loads cannot be proven in bounds never reaches the Device.
_, unproven = build(
    "unproven",
    kernel=kernel_source.replace("max = 256 : i32", "max = 257 : i32"),
    expected=1,
)
assert "is not proven in bounds" in unproven.stderr, unproven.stderr

# A reference to a kernel the module does not carry is an error.
_, dangling = build(
    "dangling",
    host=host_source.replace(
        "@synthesized::@synthesized_rotary", "@synthesized::@gone"
    ),
    expected=1,
)
assert "does not name a synthesized kernel" in dangling.stderr, dangling.stderr

# The textures the buffers share must hold the kernel's output. (A library
# kernel's launch shapes the textures; a Host without one keeps them as small
# as its buffers.)
assert host_source.count("capacity_bytes = 524288 : i64") == 7
_, small = build(
    "small",
    host=re.sub(r".*udondnn_large_op_tensor.*", "", host_source).replace(
        "capacity_bytes = 524288 : i64", f"capacity_bytes = {WORDS * 2} : i64"
    ),
    library=False,
    expected=1,
)
assert (
    "synthesized kernel @synthesized_rotary writes 131072 words but the Unity "
    "buffers are 8192x8 textures" in small.stderr
), small.stderr

# Without a call the kernel is dropped and the bundle holds the library alone.
uncalled, _ = build(
    "uncalled",
    host=re.sub(r"\n\s*%rotated = [^\n]*", "", host_source),
)
manifest = json.loads((uncalled / "manifest.json").read_text(encoding="utf-8"))
assert [kernel["id"] for kernel in manifest["device"]["kernels"]] == [LIBRARY_ID]
assert not (uncalled / f"kernels/kernel_{synthesized_id}.shader").exists()

# A Host may bring every kernel itself: no Device bitcode.
alone, _ = build(
    "alone",
    host=re.sub(r".*udondnn_large_op_tensor.*", "", host_source),
    library=False,
)
manifest = json.loads((alone / "manifest.json").read_text(encoding="utf-8"))
assert [kernel["id"] for kernel in manifest["device"]["kernels"]] == [synthesized_id]
assert [site["kernel_id"] for site in manifest["dispatch_sites"]] == [synthesized_id]
assert (alone / f"kernels/kernel_{synthesized_id}.shader").is_file()

# A synchronous synthesized dispatch may lack async-effect metadata. An
# impossible budget gives one diagnostic and retains that exact original draw.
fallback, warning = build(
    "rotary-partition-fallback",
    host=re.sub(r".*udondnn_large_op_tensor.*", "", host_source),
    library=False,
    frontend=("--device-work-budget=device_cost=1",),
)
warnings = [line for line in warning.stderr.splitlines() if "cannot partition" in line]
assert len(warnings) == 1, warning.stderr
assert f"kernel {synthesized_id} (synthesized_rotary)" in warnings[0], warnings
assert "budget 1;" in warnings[0] and "original dispatch retained" in warnings[0]
fallback_manifest = json.loads((fallback / "manifest.json").read_text(encoding="utf-8"))
assert fallback_manifest["device"] == manifest["device"]
assert fallback_manifest["dispatch_sites"] == manifest["dispatch_sites"]

# A proven independent write can be split into compact, packed RenderTextures
# through the ordinary CLI. The original OpenCL event's await still supplies
# the result of the assembly dispatch, and the public export ABI is unchanged.
broadcast_output = Path(mkdtemp(prefix="broadcast-", dir=output))


def broadcast_bundle(name, *budget):
    bundle = broadcast_output / name
    result = compile_unity_artifact(
        compiler,
        bundle,
        "--host-mlir",
        root / "tests/boundary/device_partition_broadcast.mlir",
        "--device-texel-format=rgba32_float",
        *budget,
    )
    assert result.returncode == 0, (result.args, result.stdout, result.stderr)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assembly = (bundle / manifest["program"]["assembly"]).read_text(encoding="utf-8")
    return manifest, assembly


original, original_assembly = broadcast_bundle("broadcast-original")
partitioned, partitioned_assembly = broadcast_bundle(
    "broadcast-partitioned", "--device-work-budget=device_cost=606000"
)
assert original["public_abi_fingerprint"] == partitioned["public_abi_fingerprint"]
assert original["exports"] == partitioned["exports"]
old_buffers = original["device"]["buffers"]
new_buffers = partitioned["device"]["buffers"]
assert old_buffers == new_buffers[:len(old_buffers)]
assert [
    (buffer["width"], buffer["height"], buffer["format"], buffer["capacity_bytes"])
    for buffer in new_buffers[len(old_buffers):]
] == [(2048, 2, "rgba32_float", 65536)] * 2, new_buffers
assert [site["kernel_id"] for site in original["dispatch_sites"]] == [4096]
sites = partitioned["dispatch_sites"]
kernels = {kernel["id"]: kernel for kernel in partitioned["device"]["kernels"]}
assert [kernels[site["kernel_id"]]["global_size"] for site in sites] == [
    [8192, 2, 1], [8192, 2, 1], [8192, 4, 1]
], (sites, kernels)
assert [kernels[site["kernel_id"]]["name"] for site in sites] == [
    "broadcast_tile_0", "broadcast_tile_1", "broadcast_merge"
], (sites, kernels)
assert original_assembly.count("VRCSDKBaseVRCGraphics.__Blit__") == 1
assert partitioned_assembly.count("VRCSDKBaseVRCGraphics.__Blit__") == 3

# The OpenCL library's first launch supplies a wide fallback texture. These
# independent Device MLIR kernels only use a short linear row per buffer.
# The producer writes two different buffers through the same argument, so
# both targets need one common pitch even though their capacities differ.
chain = (root / "tests/boundary/device_layout_chain.mlir").read_text(encoding="utf-8")
chain_body = chain.split("\n", 1)[1].rsplit("}", 1)[0]
chain_body = re.sub(
    r"capacity_bytes = 32(?= : i64, format = \"rgba8_unorm\", resource_id = 0)",
    "capacity_bytes = 36",
    chain_body,
)
chain_body = re.sub(
    r"capacity_bytes = 32(?= : i64, format = \"rgba8_unorm\", resource_id = 2)",
    "capacity_bytes = 40",
    chain_body,
).replace(
    "    return %second : i32",
    "    %third = call @__vrc_opencl_dispatch_produce(%ta, %tc) : (i32, i32) -> i32\n"
    "    return %third : i32",
)
chain_body = re.sub(
    r"(resource_id|texture_id) = (\d+) : i32",
    lambda field: f"{field[1]} = {int(field[2]) + 7} : i32",
    chain_body,
)

for format, widths in [("rgba8_unorm", [9, 10, 10]), ("rgba32_float", [3, 3, 3])]:
    compacted, _ = build(
        f"compact-layout-chain-{format}", host=host_source + chain_body,
        frontend=(f"--device-texel-format={format}",),
    )
    manifest = json.loads((compacted / "manifest.json").read_text(encoding="utf-8"))
    buffers = manifest["device"]["buffers"][-3:]
    assert [b["width"] for b in buffers] == widths, buffers
    assert [b["height"] for b in buffers] == [1, 1, 1], buffers
    assert [b["capacity_bytes"] for b in buffers] == [36, 32, 40], buffers
    assert all(b["format"] == format for b in buffers), buffers
    kernels = {k["name"]: k for k in manifest["device"]["kernels"]}
    assert kernels["produce"]["global_size"] == [4, 2, 1]
    assert kernels["consume"]["global_size"] == [8, 1, 1]
    assert kernels["produce"]["target_texture"]["width"] == widths[1]
    assert kernels["consume"]["target_texture"]["width"] == widths[2]
print(f"unity_synthesized_dispatch=ok kernel_id={synthesized_id}")
