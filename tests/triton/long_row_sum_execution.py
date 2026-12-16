"""Prove and run the two stages of a real upstream long-row Triton sum."""

import json
import math
import os
from pathlib import Path
import struct
import sys

from fragment_execution import run as execute


def round_f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def sum_f32(terms):
    total, *rest = terms
    for value in rest:
        total = round_f32(total + value)
    return total


def run_native(compiler, runner, device, output, width, banks):
    rows, cols, tile = 3, 8193, 16384
    total = rows * cols
    output.mkdir(parents=True, exist_ok=True)
    prefix = "long_row_sum__udoncl_partial"
    stages = [(prefix if len(banks) == 1 else f"{prefix}_{index}",
               [rows, size, 1], [total], True)
              for index, size in enumerate(banks)]
    stages.append(("long_row_sum__udoncl_complete", [rows, 1, 1],
                   [rows * size for size in banks], False))
    vertex = output / "fullscreen.hlsl"
    vertex.write_text(
        "float4 vert(uint id : SV_VertexID) : SV_Position { "
        "return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n",
        encoding="utf-8",
    )
    commands = [f"vertex {vertex.as_posix()}"]
    for kernel_id, (name, grid, inputs, masked) in enumerate(stages, 1000):
        geometry = output / f"{name}.json"
        geometry.write_text(json.dumps({
            "schema_version": 1, "profile": "gather-f32", "kernel": name,
            "kernel_id": kernel_id, "words": grid[0] * grid[1], "global_size": grid,
            "local_size": [1, 1, 1], "global_offset": [0, 0, 0], "input_words": inputs,
        }), encoding="utf-8")
        bundle = output / name
        execute([compiler, "--emit-native-device-bundle", geometry, "--device-mlir", device,
                 "-o", bundle])
        fragment = bundle / f"kernels/kernel_{kernel_id}.hlsl"
        pitches = ",".join(str(min(8192, words)) for words in inputs)
        commands.append(
            f"fused {name} {fragment.as_posix()} {grid[0] * grid[1]} {grid[0]} {grid[1]} "
            f"{len(inputs)} {int(masked)} {max(inputs)} 1 {pitches}"
        )
    values = [0.125 * (column % 11) - row + 0.000031 * (column % 7)
              for row in range(rows) for column in range(cols)]
    # The NaN in row 1's last column affects its output only when unmasked.
    values[2 * cols - 1] = math.nan
    payload = output / "input.bin"
    payload.write_bytes(struct.pack(f"<{total}f", *values))
    values = struct.unpack(f"<{total}f", payload.read_bytes())
    commands.extend((f"buffer 1 {total}", f"load 1 {4 * total} {payload.as_posix()}"))
    for index, size in enumerate(banks, 2):
        commands.append(f"buffer {index} {rows * size}")
    output_handle = len(banks) + 2
    commands.append(f"buffer {output_handle} {rows}")
    counts = (0, 1, 8191, 8192, 8193)
    for count in counts:
        result = output / f"out-{count}.bin"
        for index, (name, _, _, _) in enumerate(stages[:-1], 2):
            commands.extend((f"fill {index} ffffffff", f"dispatch {name} 3 1 {index:x} {count:x}"))
        handles = " ".join(f"{index:x}" for index in range(2, output_handle + 1))
        commands.extend((f"fill {output_handle} ffffffff",
                         f"dispatch {stages[-1][0]} {len(banks) + 1} {handles}",
                         f"save {output_handle} {rows} {result.as_posix()}"))
    trace = output / "long-row-sum.trace"
    trace.write_text("\n".join(commands) + "\n", encoding="utf-8")
    environment = dict(os.environ, UDONCL_NATIVE_RESIDENT="1",
                       UDONCL_NATIVE_SHADER_CACHE=str(output / "shaders"))
    if sys.platform != "win32":
        icds = list(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
        assert icds, "install mesa-vulkan-drivers and libvulkan-dev"
        environment["VK_DRIVER_FILES"] = environment["VK_ICD_FILENAMES"] = str(icds[0])
    result = execute([runner, trace], env=environment)
    assert f"draws={len(counts) * len(stages)} " in result.stdout, result.stdout
    for count in counts:
        actual = struct.unpack(f"<{rows}f", (output / f"out-{count}.bin").read_bytes())
        for row, value in enumerate(actual):
            terms = (*values[row * cols:row * cols + count], *(7.0,) * (tile - count))
            expected = math.fsum(terms)
            if math.isnan(expected):
                assert math.isnan(value), (row, count, value, expected)
            else:
                partials = [sum_f32(terms[start:start + width])
                            for start in range(0, tile, width)]
                staged = sum_f32(partials)
                assert math.isclose(value, staged, rel_tol=1e-7, abs_tol=1e-4), (
                    row, count, value, staged,
                )
                # Relative error cannot bound a cancellation-heavy sum by
                # itself. Count the maximum number of f32 additions from a
                # contribution through its partial and the completion.
                unit_roundoff = 2 ** -24
                roundings = width + len(partials) - 2
                error_factor = roundings * unit_roundoff / (1 - roundings * unit_roundoff)
                assert abs(value - expected) <= error_factor * math.fsum(map(abs, terms))
    print(result.stdout, end="")


def main():
    optimizer, output, *native = (Path(value).resolve() for value in sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("long_row_sum.ttir")
    lowering = "--vrc-lower-triton-to-gather=buffer-sizes=24579,3 program-grid=3,1,1"
    device = output / "long-row-sum.mlir"
    execute([optimizer, source, lowering, "--canonicalize", "-o", device])
    proven = execute([optimizer, device, "--vrc-prove-synthesized-gather-kernels"]).stdout
    assert proven.count("vrc.gather_proven") == 2, proven
    assert "vrc.opencl_reduction_entry" in proven, proven
    assert "gpu.func @long_row_sum__udoncl_partial" in proven, proven
    assert "gpu.func @long_row_sum__udoncl_complete" in proven, proven
    assert "known_grid_size = array<i32: 3, 2, 1>" in proven, proven
    assert "known_grid_size = array<i32: 3, 1, 1>" in proven, proven
    assert "7.000000e+00" in proven and "scf.if" in proven, proven
    assert "max = 8193 : i32" in proven, proven
    budget = output / "long-row-budget.mlir"
    execute([optimizer, source, lowering + " reduction-draw-budget=17000 fragment-weight=256", "--canonicalize",
             "-o", budget])
    budget_proven = execute([optimizer, budget, "--vrc-prove-synthesized-gather-kernels"]).stdout
    assert budget_proven.count("vrc.gather_proven") == 5, budget_proven
    for index in range(4):
        assert f"gpu.func @long_row_sum__udoncl_partial_{index}" in budget_proven, budget_proven
    refused = execute([optimizer, source, lowering + " reduction-draw-budget=768 fragment-weight=256"], expected=1)
    assert "row sum cannot fit the draw budget" in refused.stderr, refused.stderr
    if native:
        run_native(*native, device, output / "direct-capacity", 8192, [2])
        run_native(*native, budget, output / "draw-budget", 5410, [1, 1, 1, 1])


if __name__ == "__main__":
    main()
