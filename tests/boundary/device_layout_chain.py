"""Check texture pitch at the linked artifact boundary across different grids."""

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infrastructure"))
from unity_artifact import compile_unity_artifact

compiler, output = sys.argv[1:]
output = Path(output).resolve()
output.mkdir(parents=True, exist_ok=True)
fixture = Path(__file__).with_suffix(".mlir")

bundle = output / "bundle"
result = compile_unity_artifact(compiler, bundle, "--host-mlir", fixture)
assert result.returncode == 0, (result.args, result.stdout, result.stderr)
manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
buffers = manifest["device"]["buffers"]
assert [(b["width"], b["height"], b["capacity_bytes"]) for b in buffers] == [
    (8, 1, 32),
    (8, 1, 32),
    (8, 1, 32),
]
kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
assert kernels["produce"]["global_size"] == [4, 2, 1]
assert kernels["consume"]["global_size"] == [8, 1, 1]
for name in kernels:
    hlsl = (bundle / f"kernels/kernel_{kernels[name]['id']}.hlsl").read_text(
        encoding="utf-8"
    )
    row = re.search(r"_VRC_Input\.Load\(int3\(int\(\w+\), int\((\w+)\)", hlsl)
    assert row, hlsl
    pitch = re.search(rf"uint {row[1]} = \(\w+ / (\w+)\);", hlsl)
    assert pitch and f"uint {pitch[1]} = 8u;" in hlsl, (
        f"{name} must address the actual 8-word input texture row",
        hlsl,
    )

# The dispatch writes only its logical output even if the same allocation has
# a longer tail. The next dispatch still reads the shared texture's full pitch.
oversized = output / "oversized.mlir"
oversized.write_text(
    fixture.read_text(encoding="utf-8").replace(
        "capacity_bytes = 32 : i64, format = \"rgba8_unorm\", resource_id = 1",
        "capacity_bytes = 64 : i64, format = \"rgba8_unorm\", resource_id = 1",
    ),
    encoding="utf-8",
)
oversized_bundle = output / "oversized"
result = compile_unity_artifact(
    compiler, oversized_bundle, "--host-mlir", oversized,
    "--device-texel-format=rgba32_float",
)
assert result.returncode == 0, (result.args, result.stdout, result.stderr)
manifest = json.loads((oversized_bundle / "manifest.json").read_text(encoding="utf-8"))
shared = manifest["device"]["buffers"][1]
assert (shared["width"], shared["height"], shared["capacity_bytes"]) == (4, 1, 64)
hlsl = (
    oversized_bundle / f"kernels/kernel_{kernels['produce']['id']}.hlsl"
).read_text(encoding="utf-8")
assert "discard;" in hlsl, hlsl

# A six-word draw would replace two other live words in the destination's
# second four-word texel. The draw has no way to preserve those channels.
partial = output / "split-texel.mlir"
source = fixture.read_text(encoding="utf-8")
producer, consumer = source.split("    gpu.func @consume", maxsplit=1)
producer = (
    producer.replace("memref<8xf32>", "memref<6xf32>")
    .replace("array<i32: 4, 2, 1>", "array<i32: 6, 1, 1>")
    .replace("vrc.words = 8", "vrc.words = 6")
    .replace("arith.constant 4", "arith.constant 6")
)
partial.write_text(producer + "    gpu.func @consume" + consumer, encoding="utf-8")
result = compile_unity_artifact(
    compiler, output / "split-texel", "--host-mlir", partial,
    "--device-texel-format=rgba32_float",
)
assert result.returncode != 0, (result.args, result.stdout, result.stderr)
assert "kernel output ends inside a texel shared" in result.stderr, result.stderr

# Two calls of one kernel bind different physical pitches to the same slots.
# Until the planner can unify those layouts, the artifact would be incorrect
# if it used one shader with an unrelated pitch heuristic for both calls.
conflicting = output / "conflicting.mlir"
conflicting.write_text(
    oversized.read_text(encoding="utf-8").replace(
        "call @__vrc_opencl_dispatch_consume(%tb, %tc)",
        "call @__vrc_opencl_dispatch_produce(%tb, %tc)",
    ),
    encoding="utf-8",
)
result = compile_unity_artifact(
    compiler, output / "conflicting", "--host-mlir", conflicting
)
assert result.returncode != 0, "incompatible dispatch pitches must fail the build"
assert "dispatches bind incompatible physical texture pitches" in result.stderr, (
    result.stderr
)

# A conservative input memref can exceed one launch's buffer. Both launches
# read only the first eight words. An eight-word single row may share the
# larger shader pitch because its in-range physical x coordinates agree.
single_row = output / "single-row-pitches.mlir"
producer, remainder = fixture.read_text(encoding="utf-8").split(
    "    gpu.func @consume", maxsplit=1
)
producer = producer.replace("%src: memref<8xf32>", "%src: memref<32xf32>").replace(
    "memref.load %src[%i] : memref<8xf32>",
    "memref.load %src[%i] : memref<32xf32>",
)
source = (producer + "    gpu.func @consume" + remainder).replace(
    "capacity_bytes = 32 : i64, format = \"rgba8_unorm\", resource_id = 0",
    "capacity_bytes = 128 : i64, format = \"rgba8_unorm\", resource_id = 0",
).replace(
    "call @__vrc_opencl_dispatch_produce(%ta, %tb)",
    "call @__vrc_opencl_dispatch_produce(%ta, %tc)",
).replace(
    "call @__vrc_opencl_dispatch_consume(%tb, %tc)",
    "call @__vrc_opencl_dispatch_produce(%tb, %tc)",
)
single_row.write_text(source, encoding="utf-8")
result = compile_unity_artifact(
    compiler, output / "single-row-pitches", "--host-mlir", single_row,
    "--device-texel-format=rgba32_float",
)
assert result.returncode == 0, (result.args, result.stdout, result.stderr)
