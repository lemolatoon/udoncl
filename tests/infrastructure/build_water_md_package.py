"""Build and check the Unity package artifact for the Water MD sample."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


root = Path(__file__).resolve().parents[2]
UNITY_TEXEL_FORMAT = "rgba32_float"
TARGET = "water-md-unity-library"
PARTICLES = 4096
STATE_WORDS = 8
ORDER_WORDS = 4


def run(command, *, timeout):
    subprocess.run([str(arg) for arg in command], check=True, timeout=timeout)


def build_artifact(args, binary, texel_format):
    if binary.exists():
        shutil.rmtree(binary)
    binary.mkdir(parents=True)
    run(
        [
            args.cmake, "-S", root / "examples/water-md", "-B", binary, "-G", args.generator,
            f"-DCMAKE_MAKE_PROGRAM={args.make_program}", f"-DUdonCL_DIR={root / 'cmake'}",
            f"-DUDONCLC_EXECUTABLE={Path(args.compiler).resolve()}",
            f"-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}",
            f"-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}",
            f"-DWATER_MD_TEXEL_FORMAT={texel_format}",
        ],
        timeout=600,
    )
    run([args.cmake, "--build", binary, "--target", TARGET], timeout=1800)
    return binary / "udoncl" / TARGET / "artifact"


# Export -> (asynchronous, parameter names and kinds). An export that
# launches Device work is an asynchronous Start* method of the binding.
EXPORTS = {
    "Initialize": (True, [("seed", "i32")]),
    "Step": (True, [("steps", "i32")]),
    "SetTemperatureGrid": (True, [("grid", "i32_array")]),
    "SetParameters": (False, [("gravity", "f32"), ("friction", "f32")]),
    "MeasureLiquidFraction": (True, []),
    "ReadLiquidFraction": (False, [("fraction", "i32_array")]),
    "InitializeFromLiquidFraction": (True, [("fraction", "i32_array")]),
    "Dispose": (False, []),
}
# Kernel -> its constant NDRange (8192 columns by rows, or one row).
KERNELS = {
    "water_neighbor_count": [8192, 2],
    "water_neighbor_build": [8192, 8],
    "water_neighbor_mutual": [8192, 8],
    "water_force": [8192, 2],
    "water_drift": [8192, 4],
    "water_kick": [8192, 4],
    "water_order": [8192, 2],
    "water_liquid_fraction": [2048, 1],
}
# Udon heap material slots a program may declare.
MATERIAL_SLOT_LIMIT = 512


def check_unity_artifact(artifact):
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"] is True
    program = manifest["program"]
    assert program["name"] == "water_md" and program["texel_format"] == UNITY_TEXEL_FORMAT, program
    assert program["binding_class"] == "UdonclWaterMdBinding", program
    assert (artifact / "host.uasm").is_file()

    exports = {export["public_name"]: export for export in manifest["exports"]}
    assert set(exports) == set(EXPORTS), sorted(exports)
    for name, (asynchronous, parameters) in EXPORTS.items():
        export = exports[name]
        assert export["async"] is asynchronous, (name, export["async"])
        assert [(p["name"], p["kind"]) for p in export["parameters"]] == parameters, (name, export["parameters"])
        assert export["result"]["kind"] == "i32", (name, export["result"])

    # The public buffers the display reads: state A (8 float words per
    # particle) and the order of the last measurement (4 float words per
    # particle, q first), both written and read by the Device and by U#.
    buffers = manifest["device"]["buffers"]
    public = {buffer["name"]: buffer for buffer in buffers if "public_access" in buffer}
    assert sorted(public) == ["order", "particles"], sorted(public)
    for name, words in [("particles", STATE_WORDS), ("order", ORDER_WORDS)]:
        buffer = public[name]
        assert buffer["public_access"] == "inout", buffer
        assert buffer["element_type"] == "float32", buffer
        assert buffer["logical_bytes"] == PARTICLES * words * 4, buffer
        assert buffer["format"] == UNITY_TEXEL_FORMAT, buffer
        assert buffer["source"] == {"kind": "host_variable", "symbol": name}, buffer
    particles = public["particles"]

    kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
    assert set(kernels) == set(KERNELS), sorted(kernels)
    for name, kernel in kernels.items():
        assert kernel["profile"] == "gather-f32", (name, kernel["profile"])
        assert kernel["global_size"][:2] == KERNELS[name], (name, kernel["global_size"])
        assert len(kernel["args"]) <= 16, name
        assert len([arg for arg in kernel["args"] if arg.get("access") == "write"]) == 1, name

    sites = manifest["dispatch_sites"]
    materials = manifest["dispatch_materials"]
    assert len(materials) == len(sites) <= MATERIAL_SLOT_LIMIT

    binding = (artifact / "binding.cs").read_text(encoding="utf-8")
    for method in [
        "public int StartInitialize(int seed, UdonSharpBehaviour receiver, string completionEvent)",
        "public int StartStep(int steps, UdonSharpBehaviour receiver, string completionEvent)",
        "public int TryDispose(out int result)",
        "public int StartSetTemperatureGrid(int[] grid, UdonSharpBehaviour receiver, string completionEvent)",
        "public int TrySetParameters(float gravity, float friction, out int result)",
        "public int StartMeasureLiquidFraction(UdonSharpBehaviour receiver, string completionEvent)",
        "public int TryReadLiquidFraction(int[] fraction, out int result)",
        "public int StartInitializeFromLiquidFraction(int[] fraction, UdonSharpBehaviour receiver, "
        "string completionEvent)",
        "public int TryWriteParticles(float[] source)",
        "public int StartReadParticles(float[] destination, UdonSharpBehaviour receiver, string completionEvent)",
        "public RenderTexture GetParticlesTexture()",
        "public const int ParticlesTextureWidth = 2048;",
        "public const int ParticlesTextureHeight = 4;",
        "public RenderTexture GetOrderTexture()",
        "public const int OrderTextureWidth = 2048;",
        f"public const int OrderTextureHeight = {public['order']['height']};",
        "public int EnsureDeviceBuffersCreated()",
    ]:
        assert method in binding, method
    # While a step (or any export or readback) is pending, the binding
    # rejects a new temperature grid with StatusBusy before it reaches the
    # Host; U# retries on a later frame.
    body = method_body(binding, "public int StartSetTemperatureGrid(")
    busy = body.index("if (busy || readbackBusy)\n                return StatusBusy;")
    assert busy < body.index("busy = true;") < body.index('SendCustomEvent("__0_SetTemperatureGrid")'), body
    print(
        f"unity_library={TARGET} program=water_md texel_format={UNITY_TEXEL_FORMAT} "
        f"exports={len(exports)} kernels={len(kernels)} dispatch_sites={len(sites)} "
        f"materials={len(materials)}/{MATERIAL_SLOT_LIMIT} raw_heap_words={program['raw_heap_words']} "
        f"public=particles({particles['public_access']})"
    )


def method_body(source, signature):
    """The text of the C# method that starts with `signature`."""
    start = source.index(signature)
    end = source.index("\n        }\n", start)
    return source[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["cmake", "generator", "make-program", "compiler", "clang", "llvm-link"]:
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    unity = build_artifact(args, args.output.resolve() / "unity", UNITY_TEXEL_FORMAT)
    check_unity_artifact(unity)


if __name__ == "__main__":
    main()
