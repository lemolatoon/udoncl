"""Check the physical layout of a closed producer and two consumers."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infrastructure"))
from unity_artifact import unity_artifact_commands


TRANSPOSE = "#vrcgpu.texture_transpose<32, 64>"


def run(command):
    result = subprocess.run([str(arg) for arg in command], text=True,
                            capture_output=True, timeout=120)
    assert result.returncode == 0, (result.args, result.stdout, result.stderr)
    return result.stdout


def compile_case(compiler, output, fixture, texel_format, *options):
    root = Path(mkdtemp(prefix=f"{texel_format}-", dir=output))
    bundle = root / "bundle"
    for command in unity_artifact_commands(
        compiler, bundle, root, "--host-mlir", fixture,
        f"--device-texel-format={texel_format}", *options,
    ):
        run(command)
    device = (root / "linked" / "artifact.mlir").read_text(encoding="utf-8")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return device, bundle, manifest


def render(renderer, vertex, bundle, manifest, texel_words, mode,
           rows=32, columns=64):
    kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
    fragments = [bundle / f"kernels/kernel_{kernels[name]['id']}.hlsl"
                 for name in ("fill_words", "select_words", "select_twice")]
    if mode == "transpose":
        for fragment in fragments[1:]:
            hlsl = fragment.read_text(encoding="utf-8")
            assert not re.search(rf"\b(?:{rows}|{columns})u\b", hlsl), hlsl
    if renderer and (texel_words == 1 or sys.platform == "win32"):
        print(run([renderer, texel_words, mode, rows, columns, *fragments, vertex]), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("renderer", type=Path, nargs="?")
    parser.add_argument("--triton-optimizer", type=Path)
    args = parser.parse_args()
    compiler, renderer = args.compiler, args.renderer
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = Path(__file__).with_suffix(".mlir")
    source = fixture.read_text(encoding="utf-8")
    first, second = source.split("gpu.func @select_twice")
    assert "%value = memref.load %source[%address]" in second
    mixed = output / "mixed.mlir"
    mixed.write_text(
        first + "gpu.func @select_twice" +
        second.replace("%value = memref.load %source[%address]",
                       "%value = memref.load %source[%i]"),
        encoding="utf-8",
    )
    transfer = output / "transfer.mlir"
    transfer.write_text(source.replace(
        "    return %twice : i32", """
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 8192 : i32
    %copied = vrc.buffer_copy %temporary, %first, %zero, %zero, %bytes
        : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    return %twice : i32"""),
        encoding="utf-8",
    )
    vertex = output / "fullscreen.hlsl"
    vertex.write_text(
        "float4 vert(uint id : SV_VertexID) : SV_Position "
        "{ return float4(id == 2 ? 3.0 : -1.0, "
        "id == 1 ? 3.0 : -1.0, 0, 1); }\n",
        encoding="utf-8",
    )
    for texel_format, words in (("rgba8_unorm", 1), ("rgba32_float", 4)):
        device, bundle, manifest = compile_case(compiler, output, fixture, texel_format)
        assert device.count(TRANSPOSE) == 3, (
            "the producer and both consumers should share the transpose",
            bundle,
        )
        assert manifest["program"].get("texel_format", "rgba8_unorm") == texel_format
        render(renderer, vertex, bundle, manifest, words, "transpose")

        device, bundle, baseline = compile_case(compiler, output, mixed, texel_format)
        assert "vrc.texture_transpose" not in device, bundle
        assert manifest["device"]["buffers"] == baseline["device"]["buffers"]
        assert manifest["public_abi_fingerprint"] == baseline["public_abi_fingerprint"]
        render(renderer, vertex, bundle, baseline, words, "mixed")

    odd = output / "odd.mlir"
    rows, columns = 31, 67
    odd.write_text(
        source.replace("2048", str(rows * columns))
              .replace("capacity_bytes = 8192", f"capacity_bytes = {rows * columns * 4}")
              .replace("%rows = arith.constant 32", f"%rows = arith.constant {rows}")
              .replace("%columns = arith.constant 64", f"%columns = arith.constant {columns}"),
        encoding="utf-8",
    )
    device, bundle, manifest = compile_case(compiler, output, odd, "rgba32_float")
    assert device.count(f"#vrcgpu.texture_transpose<{rows}, {columns}>") == 3, bundle
    render(renderer, vertex, bundle, manifest, 4, "transpose", rows, columns)

    if args.triton_optimizer:
        ttir = fixture.parents[1] / "infrastructure/triton" / "layout_transpose.ttir"
        lowered = run([
            args.triton_optimizer, ttir,
            "--vrc-lower-triton-to-gather=buffer-sizes=2048,2048 program-grid=64,1,1",
            "--canonicalize",
        ])
        triton = re.search(
            r"^    gpu.func @transpose_probe\b.*?^    }$", lowered,
            re.MULTILINE | re.DOTALL,
        )[0].replace("@transpose_probe", "@select_words")
        mixed_frontends = re.sub(
            r"^    gpu.func @select_words\b.*?^    }$", lambda match: triton,
            source, count=1, flags=re.MULTILINE | re.DOTALL,
        )
        assert mixed_frontends != source
        cross_language = output / "triton-and-synthesized.mlir"
        cross_language.write_text(mixed_frontends, encoding="utf-8")
        device, bundle, manifest = compile_case(
            compiler, output, cross_language, "rgba32_float",
        )
        assert device.count(TRANSPOSE) == 3, bundle
        render(renderer, vertex, bundle, manifest, 4, "transpose")

    device, bundle, _ = compile_case(compiler, output, transfer, "rgba8_unorm")
    assert "vrc.texture_transpose" not in device, bundle
    device, bundle, _ = compile_case(
        compiler, output, fixture, "rgba8_unorm", "--capture-dispatch-sites=0",
    )
    assert "vrc.texture_transpose" not in device, bundle


if __name__ == "__main__":
    main()
