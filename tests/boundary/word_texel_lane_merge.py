"""Run a kernel whose word lanes diverge with four words per RGBA32 texel.

tests/infrastructure/word_texel_lane_merge is a Unity library whose Host launches one
user OpenCL C kernel, lane_merge, with DEVICE_TEXEL_FORMAT rgba32_float: one
fragment computes the four words of a texel, so neighbouring words take
different branches and the shader merges the branch results per lane. This
builds it through the source-tree UdonCL package and runs its kernel shader
on the native fragment renderer (D3D11 WARP, compiled by D3DCompile like
Unity's D3D11 shaders), which must reproduce the CPU reference bit for bit.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
for name in ("cmake", "generator", "make-program", "compiler", "clang",
             "llvm-link", "runner"):
    parser.add_argument(f"--{name}", required=True)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
output = args.output.resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)


def run(command):
    result = subprocess.run(
        [str(value) for value in command], text=True, capture_output=True,
        timeout=600,
    )
    assert result.returncode == 0, (command, result.stdout, result.stderr)
    return result


binary = output / "build"
run([
    args.cmake, "-S", root / "tests/infrastructure/word_texel_lane_merge", "-B", binary,
    "-G", args.generator, f"-DCMAKE_MAKE_PROGRAM={args.make_program}",
    f"-DUdonCL_DIR={root / 'cmake'}",
    f"-DUDONCLC_EXECUTABLE={Path(args.compiler).resolve()}",
    f"-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}",
    f"-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}",
])
run([args.cmake, "--build", binary, "--target", "word-texel-lane-merge"])
artifact = binary / "udoncl/word-texel-lane-merge/artifact"
manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
assert manifest["ready_for_unity"] is True
assert manifest["program"]["texel_format"] == "rgba32_float", manifest["program"]
kernels = {kernel["name"]: kernel["id"] for kernel in manifest["device"]["kernels"]}
assert kernels == {"lane_merge": 1024}, kernels
fragment = artifact / "kernels/kernel_1024.hlsl"
# The branches of the kernel differ between the lanes of a texel.
assert "bool4" in fragment.read_text(encoding="utf-8")

vertex = output / "fullscreen.hlsl"
vertex.write_text(
    "float4 vert(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n",
    encoding="utf-8",
)
result = subprocess.run([args.runner, fragment, vertex], text=True,
                        capture_output=True, timeout=300)
print(result.stdout, end="")
assert result.returncode == 0, (result.stdout, result.stderr)
assert "lane_merge_bitexact=1024/1024" in result.stdout, result.stdout
assert "divergent_texels=" in result.stdout and "divergent_texels=0/" not in result.stdout
