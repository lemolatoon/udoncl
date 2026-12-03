"""Run a natively compiled Host with two UdonONNX models.

usage: onnx_native_sessions.py COMPILER OPTIMIZER FRONTEND RUNNER PROGRAM OUTPUT

Two small graphs go through the ONNX Host pipeline and become model files
(onnx_native_models.py); PROGRAM (tests/runtime/onnx_native_sessions.c,
linked with the UdonONNX runtime over onnx_native_host.cpp) creates a
session of each by name, chains them, runs them twice and writes their
outputs, which must be ONNX Runtime's. RUNNER (onnx-host-trace) is only the
harness's runner and is not run.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

compiler, optimizer, frontend, runner, program, output = sys.argv[1:7]
output = Path(output).resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_native_harness import ROOT, Harness  # noqa: E402
from onnx_native_models import write_model  # noqa: E402

harness = Harness(compiler, optimizer, frontend, runner, output)
# The library kernels draw from their Unity HLSL on WARP too.
harness.environment["UDONCL_NATIVE_LIBRARY_GPU"] = "1"
TABLE = np.arange(15, dtype=np.float32).reshape(5, 3) * 0.5 - 2.0


def save(graph, name):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = output / f"{name}.onnx"
    onnx.save(model, str(path))
    return path


first = save(
    helper.make_graph(
        [
            helper.make_node("Mul", ["x", "two"], ["twice"]),
            helper.make_node("Add", ["twice", "one"], ["y"]),
        ],
        "first",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])],
        [
            numpy_helper.from_array(np.array(2.0, np.float32), "two"),
            numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        ],
    ),
    "first",
)
second = save(
    helper.make_graph(
        [
            helper.make_node("Relu", ["a"], ["z"]),
            helper.make_node("Gather", ["table", "ids"], ["g"], axis=0),
        ],
        "second",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2, 4, 4]),
            helper.make_tensor_value_info("ids", TensorProto.INT64, [2]),
        ],
        [
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 2, 4, 4]),
            helper.make_tensor_value_info("g", TensorProto.FLOAT, [2, 3]),
        ],
        [numpy_helper.from_array(TABLE, "table")],
    ),
    "second",
)

# The registry order is second, then first: the program finds them by name.
files = []
for index, (name, model) in enumerate((("second", second), ("first", first))):
    host = output / f"{name}-host.mlir"
    static_data = output / f"{name}-host-static"
    harness.run(
        [
            sys.executable, ROOT / "scripts/compile_onnx_mlir.py", model, "-o", host,
            "--frontend", frontend, "--lower-to-host",
            "--static-data-directory", static_data, "--model-name", name,
        ]
    )
    path = output / f"{name}.model"
    write_model(harness, name, host, static_data, model, (index + 1) << 24, path)
    files.append(path)

result = harness.run([program, files[1], files[0], output / "outputs.bin"])
print(result.stdout.strip())
# The second model's library kernels (an activation and a gather) draw from
# their Unity HLSL where the Device buffers are resident on the D3D11 device
# (UDONCL_NATIVE_LIBRARY_GPU=1 above).
if sys.platform == "win32":
    assert re.search(r"library_draws=[1-9]", result.stdout), result.stdout
got = np.fromfile(output / "outputs.bin", np.float32).reshape(2, 38)
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
first_session = ort.InferenceSession(str(first), options, providers=["CPUExecutionProvider"])
second_session = ort.InferenceSession(str(second), options, providers=["CPUExecutionProvider"])
failures = []
for run, sign in enumerate((1.0, -1.0)):
    x = (sign * (0.25 * np.arange(32, dtype=np.float32) - 4.0)).reshape(1, 2, 4, 4).astype(np.float32)
    (y,) = first_session.run(None, {"x": x})
    z, g = second_session.run(None, {"a": y, "ids": np.array([4, 1], np.int64)})
    want = np.concatenate([z.ravel(), g.ravel()])
    if not np.allclose(got[run], want, rtol=0, atol=1e-6):
        failures.append((run, got[run], want))
assert not failures, failures
print("onnx native sessions: 2 models, 2 runs match ONNX Runtime")
