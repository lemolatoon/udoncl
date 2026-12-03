"""onnx-host-trace keeps Device buffers on the GPU between draws.

usage: onnx_trace_resident.py ONNX_HOST_TRACE OUTPUT_DIRECTORY

A hand-written trace chains synthesized kernels (hand-written HLSL), a
library kernel run as its CPU build, a Host write between draws and a copy,
and saves buffers. It runs twice: with UDONCL_NATIVE_RESIDENT=0, where every
draw uploads its inputs and reads its output back, and with the default
resident memory. Every saved buffer must be bit-identical, and the resident
run must read back only where the Host reads a buffer a draw wrote: the
library kernel's input and the saves (once per buffer).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import struct
import subprocess
import sys

WIDTH, HEIGHT = 8192, 2
WORDS = WIDTH * HEIGHT
POISON = 0x7FC00001

PROLOGUE = """Texture2D<float4> _VRC_Input : register(t0);
Texture2D<float4> _VRC_Input1 : register(t1);
cbuffer Params : register(b13) { float scale; float offset; };
uint load(Texture2D<float4> input, uint index) {
  float4 texel = input.Load(int3(int(index % 8192u), int(index / 8192u), 0));
  uint2 bytes = uint2(texel.yw * 65280.0 + texel.xz * 255.0 + 0.5);
  return bytes.x | (bytes.y << 16u);
}
float4 store(uint bits) {
  return float4(bits & 255u, (bits >> 8u) & 255u, (bits >> 16u) & 255u,
                (bits >> 24u) & 255u) / 255.0;
}
float4 frag(float4 position : SV_POSITION) : SV_Target {
  uint i = uint(position.y) * 8192u + uint(position.x);
"""

KERNELS = {
    # name: (inputs, scalars, body)
    "scale_add": (
        1,
        2,
        "  precise float x = asfloat(load(_VRC_Input, i));\n"
        "  precise float y = x * scale + offset;\n"
        "  return store(asuint(y));\n",
    ),
    "sum2": (
        2,
        0,
        "  precise float a = asfloat(load(_VRC_Input, i));\n"
        "  precise float b = asfloat(load(_VRC_Input1, i));\n"
        "  precise float c = a + b;\n"
        "  return store(asuint(c));\n",
    ),
}


def float_word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def pattern(count, seed):
    state = seed
    words = []
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        words.append(float_word(((state >> 8) % 4096) / 64.0))
    return words


def trace_lines(directory):
    lines = []
    for name, (inputs, scalars, body) in KERNELS.items():
        shader = directory / f"{name}.hlsl"
        shader.write_text(PROLOGUE + body + "}\n", encoding="utf-8")
        lines.append(f"fused {name} {shader} {WORDS} {WIDTH} {HEIGHT} {inputs} {scalars}")
    a, b, c, d, e = 0x11, 0x12, 0x13, 0x14, 0x15
    for handle in (a, b, c, d, e):
        lines.append(f"buffer {handle:x} {WORDS}")
        lines.append(f"fill {handle:x} {POISON:x}")
    lines.append(f"words {a:x} {WORDS} " + " ".join(f"{word:x}" for word in pattern(WORDS, 1)))
    two, one = float_word(2.0), float_word(1.0)
    half, minus3 = float_word(0.5), float_word(-3.0)
    # A chain of draws; the Host reads none of its intermediates.
    lines.append(f"dispatch scale_add 4 {a:x} {b:x} {two:x} {one:x}")
    lines.append(f"dispatch scale_add 4 {b:x} {c:x} {half:x} {minus3:x}")
    # A library kernel runs on the CPU: it reads C, a draw's output.
    lines.append(f"dispatch udononnx_unary_f32 4 {c:x} {d:x} 3 {WORDS:x}")
    lines.append(f"dispatch sum2 3 {d:x} {a:x} {e:x}")
    # A Host write between draws reaches the next draw.
    lines.append(f"words {a:x} 4 " + " ".join(f"{float_word(-7.25):x}" for _ in range(4)))
    lines.append(f"dispatch sum2 3 {a:x} {e:x} {b:x}")
    # A copy across rows from a buffer only the GPU holds.
    lines.append(f"copy {b:x} {c:x} 0 32000 4000")
    saves = []
    for handle in (b, c, e, e):
        path = directory / f"save-{len(saves)}.bin"
        lines.append(f"save {handle:x} {WORDS} {path}")
        saves.append(path)
    return lines, saves


def run(runner, directory, resident):
    directory.mkdir(parents=True, exist_ok=True)
    lines, saves = trace_lines(directory)
    trace = directory / "chain.trace"
    trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
    environment = dict(os.environ)
    environment.pop("UDONCL_NATIVE_D3D11_DEVICE", None)
    if not resident:
        environment["UDONCL_NATIVE_RESIDENT"] = "0"
    result = subprocess.run(
        [runner, trace], capture_output=True, text=True, env=environment, timeout=600
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    print(("resident: " if resident else "in memory: ") + result.stdout.strip())
    return result.stdout, [path.read_bytes() for path in saves]


def main():
    runner, output = sys.argv[1], Path(sys.argv[2])
    _, want = run(runner, output / "memory", resident=False)
    stdout, got = run(runner, output / "resident", resident=True)
    for index, (expected, actual) in enumerate(zip(want, got)):
        assert expected == actual, f"save {index} differs from the in-memory run"
    assert "dispatches=5 draws=4" in stdout, stdout
    fields = dict(re.findall(r"(\w+)=(\d+)", stdout))
    assert fields.get("resident") == "1", stdout
    # The library kernel's input C, then the saves of B, C and E (E once).
    assert fields.get("readbacks") == "4", stdout
    assert fields.get("device_copies") == "1", stdout
    print("ok")


if __name__ == "__main__":
    main()
