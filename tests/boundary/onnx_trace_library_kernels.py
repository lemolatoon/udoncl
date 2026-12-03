"""onnx-host-trace draws the library kernels on the GPU from their Unity HLSL.

usage: onnx_trace_library_kernels.py COMPILER OPTIMIZER FRONTEND RUNNER OUTPUT

The library Device kernels an ONNX Host dispatches (UdonBLAS, UdonDNN,
UdonATen, UdonONNXOperators) get their HLSL as a Unity build gets it:
onnx_native_harness.py describes them from the Host's dispatch sites
(vrc-describe-unity-device-kernels) and udonclc imports each one from the
linked Device libraries next to the runner. Small graphs that dispatch
several library kernels run twice from one trace: with
UDONCL_NATIVE_LIBRARY_GPU=1, where every library dispatch must be a draw
(library_draws), and with UDONCL_NATIVE_LIBRARY_GPU=0, where the CPU builds
compute them. Both runs must match ONNX Runtime, and a graph whose library
kernels only move words must give bit-identical outputs in both. Without
the variable the library kernels draw only on a hardware adapter: on WARP
(software) the trace runs its CPU builds, bit for bit the =0 run. The
graphs run once more with the HLSL of an rgba32_float Unity library (four
words per texel, every kernel lane-merged), which must give the
rgba8_unorm draws' outputs bit for bit.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from onnx import helper

compiler, optimizer, frontend, runner, output = sys.argv[1:6]
output = Path(output).resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_native_harness import Harness, Session  # noqa: E402
import onnx_op_cases as cases  # noqa: E402

harness = Harness(compiler, optimizer, frontend, runner, output)
(output / "rgba32").mkdir()
wide = Harness(compiler, optimizer, frontend, runner, output / "rgba32", texel_format="rgba32_float")
for drawing in (harness, wide):
    drawing.environment["UDONCL_NATIVE_LIBRARY_GPU"] = "1"
rng = np.random.default_rng(0x1B)


def counter(stdout, name):
    found = re.search(rf"\b{name}=(\d+)", stdout)
    assert found, (name, stdout)
    return int(found.group(1))


def record(harness, case, want):
    """The Session of `case` compiled by `harness`, with every input bound
    and every output saved, and the paths of the saved outputs."""
    host, kernels, _ = harness.compile_library(case.save(harness.output), case.name, [])
    for line in kernels:
        assert line.split()[{"fused": 9, "library": 6}[line.split()[0]]] == str(harness.texel_words), line
    session = Session(harness, case.name, host, kernels)
    for index, item in enumerate(case.model.graph.input):
        words = cases.words_of(case.feeds[item.name])
        assert session.bind(0, index, session.buffer(len(words), words)) == 0, item.name
    pointers = []
    for index, tensor in enumerate(want):
        pointers.append(session.buffer(tensor.size))
        assert session.bind(1, index, pointers[-1]) == 0, index
    assert session.run() == 0
    saved = [session.save(pointer, tensor.size, f"output{index}") for index, (pointer, tensor) in enumerate(zip(pointers, want))]
    return session, kernels, saved


def outputs(saved, want):
    return [np.frombuffer(path.read_bytes(), np.float32).reshape(tensor.shape) for path, tensor in zip(saved, want)]


def rerun(case, saved, want, setting):
    """Runs the trace of `case` again with UDONCL_NATIVE_LIBRARY_GPU set to
    `setting` (None: unset): its stdout and outputs."""
    for path in saved:
        path.unlink()
    environment = dict(harness.environment)
    environment.pop("UDONCL_NATIVE_LIBRARY_GPU")
    if setting is not None:
        environment["UDONCL_NATIVE_LIBRARY_GPU"] = setting
    result = subprocess.run(
        [str(runner), str(output / f"{case.name}.trace")],
        text=True,
        capture_output=True,
        env=environment,
        timeout=600,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout, outputs(saved, want)


def run(case, exact, expected_kernels):
    """Runs `case` with the library kernels on the GPU, on the CPU and by
    default, and on the GPU with rgba32_float texels. `exact`: its library
    kernels only move words. `expected_kernels`: the library kernels it must
    dispatch."""
    want = case.reference()
    session, kernels, saved = record(harness, case, want)
    declared = {line.split()[1] for line in kernels if line.startswith("library ")}
    library = [line.split()[1] for line in session.lines if line.startswith("dispatch ") and "_fused_" not in line.split()[1]]
    assert set(expected_kernels) <= set(library), (case.name, sorted(set(library)))
    assert set(library) <= declared, (case.name, sorted(set(library) - declared))

    gpu = session.execute().stdout
    assert counter(gpu, "library_draws") == len(library), (case.name, gpu)
    on_gpu = outputs(saved, want)
    stdout, on_cpu = rerun(case, saved, want, "0")
    assert counter(stdout, "library_draws") == 0, stdout
    stdout, by_default = rerun(case, saved, want, None)
    hardware = "(hardware)" in stdout
    assert counter(stdout, "library_draws") == (len(library) if hardware else 0), stdout
    for index, got in enumerate(by_default):
        assert got.tobytes() == (on_gpu if hardware else on_cpu)[index].tobytes(), (case.name, "default", index)
    session, _, saved = record(wide, case, want)
    assert counter(session.execute().stdout, "library_draws") == len(library), case.name
    on_wide = outputs(saved, want)

    absolute, relative = case.tolerance
    for index, (expected, got_gpu, got_cpu) in enumerate(zip(want, on_gpu, on_cpu)):
        for label, got in (("gpu", got_gpu), ("cpu", got_cpu)):
            assert np.isfinite(got).all(), (case.name, label, index)
            error = np.abs(got - expected)
            assert (error <= absolute + relative * np.abs(expected)).all(), (case.name, label, index, float(error.max()))
        assert got_gpu.tobytes() == on_wide[index].tobytes(), (case.name, "rgba32_float", index)
        same = got_gpu.tobytes() == got_cpu.tobytes()
        if exact:
            assert same, (case.name, index)
        difference = float(np.abs(got_gpu - got_cpu).max())
        print(
            f"{case.name}: output {index} library_draws={len(library)} kernels={','.join(sorted(set(library)))} "
            f"gpu_cpu={'bit-identical' if same else f'max_difference={difference:.3g}'} rgba32_float=bit-identical"
        )


run(
    cases.gemm(rng, 4, 9, 6, trans_a=1, trans_b=1, bias_shape=(), name="gemm_scalar_bias"),
    False,
    ["udonblas_arena_sgemm", "udondnn_large_op_tensor", "udononnx_transpose_f32"],
)
run(
    cases.conv(rng, (2, 4, 8, 8), 8, (3, 3), pads=(1, 1, 1, 1), name="conv_bias"),
    False,
    ["udondnn_large_convolution"],
)
run(
    cases.make_case(
        "batched_matmul",
        [helper.make_node("MatMul", ["a", "b"], ["y"])],
        {"a": rng.standard_normal((2, 3, 16, 32)).astype(np.float32)},
        ["y"],
        {"b": rng.standard_normal((2, 3, 32, 8)).astype(np.float32)},
        tolerance=(1e-5, 1e-4),
    ),
    False,
    ["udonblas_arena_sgemm_strided_batched"],
)
run(
    cases.make_case(
        "transpose",
        [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1, 3])],
        {"x": rng.standard_normal((2, 6, 5, 7)).astype(np.float32)},
        ["y"],
        tolerance=(0.0, 0.0),
    ),
    True,
    ["udononnx_transpose_f32"],
)
print("library kernels drew on the GPU and matched their CPU builds")
