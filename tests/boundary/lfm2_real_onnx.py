"""Decode the pinned LFM2.5-1.2B-JP q4 model natively against ONNX Runtime.

usage: lfm2_real_onnx.py COMPILER OPTIMIZER FRONTEND RUNNER CLANG LLVM_LINK
                         CMAKE MAKE_PROGRAM OUTPUT [--triton-argmax-mlir MLIR]

The model compiles through udoncl_add_onnx_host_library (a CMake project of
one call) with batch_size = 1, sequence_length = 1, past_sequence_length
bounded at 32767 and total_sequence_length = past_sequence_length + 1, the
library of a 32768-token conversation. Its generated Create, BindMemory and
Run are interpreted and the Device work of every run executes natively
(onnx_native_harness.py): synthesized kernels on the native renderer,
library kernels from their CPU builds.

The runs feed the ONNX Runtime GenAI oracle prompt "こんにちは" (chat
template, no system prompt) and then the greedy reply one token per run, as
the chat Host does: an all-ones attention mask of past + 1 positions, every
past key/value and its present bound to one buffer of 32768 rows (the
in-place Concat), and every present_conv copied into its past_conv buffer
after the run (clEnqueueCopyBuffer). Feeding the oracle tokens (teacher
forcing) is greedy decoding as long as every argmax matches, which the
test requires:

- the argmax of the logits after the prompt and after each reply token is
  the ORT greedy reply [55217, 1262, ..., 10391];
- every logit is within LOGIT_TOLERANCE of ONNX Runtime with float
  activations (every MatMulNBits at accuracy_level 0). The shipped graph
  runs its 92 linear layers at accuracy_level 4, which quantizes the
  activations to int8 in ONNX Runtime; its logits differ from the float
  ones by up to about 0.6 (ORT against itself), so it is only compared for
  its argmax and reported. Against float ORT the difference is the
  summation order of the same float operations (split-K, fused sums,
  two-pass softmax) through 16 layers: about 1e-4 on logits of order 10,
  a few float ulps of accumulated rounding. The tolerance 1e-3 leaves ten
  times that and is still a thousandth of the smallest top-2 margin of the
  reply (about 1.0), so it can neither hide a wrong operator (those give
  errors of order 1) nor be what keeps the argmax.

On Windows, `--triton-argmax-mlir` runs the lowered Triton LFM2 selector against
the graph's logits on the same native Device. A Device copy feeds each selected
token back to the next model run. The test checks these consumed tokens against
the same reference reply and still compares the full logits to ONNX Runtime.
`--rms-norm-device-variant` additionally checks the two lowered Triton kernels
on the graph's single-row weighted RMSNorm dispatches. The multirow Q/K norms
continue to use the arena kernels.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

parser = argparse.ArgumentParser(description=__doc__)
for argument in ("compiler", "optimizer", "frontend", "runner", "clang", "llvm_link",
                 "cmake", "make_program", "output"):
    parser.add_argument(argument)
parser.add_argument("--triton-argmax-mlir", type=Path)
parser.add_argument("--rms-norm-device-variant", type=Path, nargs=2)
args = parser.parse_args()
compiler, optimizer, frontend, runner = args.compiler, args.optimizer, args.frontend, args.runner
clang, llvm_link, cmake, make_program = args.clang, args.llvm_link, args.cmake, args.make_program
output = Path(args.output).resolve()
if args.triton_argmax_mlir and sys.platform != "win32":
    parser.error("Triton ArgMax integration requires the Windows resident renderer")
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_native_harness import POISON, Harness, Session  # noqa: E402

BOUND = 32767
PITCH = BOUND + 1
VOCAB = 65536
PROMPT = [1, 6, 6423, 708, 55217, 1262, 3939, 1425, 7, 708, 6, 64015, 708]
REPLY = [55217, 1262, 3939, 1425, 8668, 5710, 30480, 27269, 12080, 2513, 4778,
         19854, 1190, 14836, 1687, 10391]
# Max |native - float ORT| over every logit of every run; see the docstring.
LOGIT_TOLERANCE = 1e-3

spec = importlib.util.spec_from_file_location("fetch_lfm2_onnx", root / "scripts/fetch_lfm2_onnx.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
model_path = Path(fetch.ensure(fetch.default_cache()))
started = time.perf_counter()

# The library of the chat Host, through the public CMake function.
project = output / "project"
project.mkdir()
(project / "CMakeLists.txt").write_text(
    "cmake_minimum_required(VERSION 3.24)\n"
    "project(lfm2_model LANGUAGES NONE)\n"
    "find_package(UdonCL 0.1 CONFIG REQUIRED)\n"
    "udoncl_add_onnx_host_library(lfm2_model\n"
    f'  MODEL "{model_path.as_posix()}"\n'
    "  DIMENSIONS batch_size=1 sequence_length=1\n"
    f"  DIMENSION_BOUNDS past_sequence_length={BOUND}\n"
    "  DIMENSION_ALIASES total_sequence_length=past_sequence_length+1\n"
    + ('  RMS_NORM_DEVICE_VARIANT ' + ' '.join(
        f'"{path.resolve().as_posix()}"' for path in args.rms_norm_device_variant) + '\n'
       if args.rms_norm_device_variant else '')
    + ')\n',
    encoding="utf-8",
)
harness = Harness(compiler, optimizer, frontend, runner, output)
harness.run(
    [
        cmake, "-S", project, "-B", project / "build", "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={make_program}",
        f"-DUdonCL_DIR={(root / 'cmake').as_posix()}",
        f"-DUDONCLC_EXECUTABLE={compiler}",
        f"-DUDONCL_CLANG_EXECUTABLE={clang}",
        f"-DUDONCL_LLVM_LINK_EXECUTABLE={llvm_link}",
        f"-DUDONCL_ONNX_FRONTEND_EXECUTABLE={frontend}",
    ],
    timeout=1800,
)
library = project / "build/udoncl-onnx/lfm2_model"
host, kernels, partial = harness.load_library(library / "host.mlir", library / "static-tensors", "lfm2")
pretty = (output / "lfm2.pretty.mlir").read_text(encoding="utf-8")
assert "udoncl.onnx_device_graph = true" in pretty
# Every present key and value is an in-place Concat of its past, written by
# a partial-output kernel.
assert pretty.count("{axis = 2 : i32, input = ") == 12, "in-place Concat pairs"
assert partial, "no partial-output kernel"
if args.rms_norm_device_variant:
    assert pretty.count("call @__vrc_opencl_dispatch_rms_norm_square_sum(") == 33
    assert pretty.count("call @__vrc_opencl_dispatch_rms_norm_weighted(") == 33
    assert pretty.count("call @__vrc_opencl_dispatch_udonaten_arena_rms_norm_reduce(") == 12
    assert pretty.count("call @__vrc_opencl_dispatch_udonaten_arena_rms_norm_finalize(") == 12
print(f"compiled in {time.perf_counter() - started:.0f} s: {len(kernels)} synthesized kernels")

if args.triton_argmax_mlir:
    config = output / "triton-argmax.json"
    config.write_text(json.dumps({
        "schema_version": 1, "profile": "gather-f32", "words": 1,
        "kernel": "lfm2_argmax_triton", "kernel_id": 1000,
        "global_size": [1, 1, 1], "local_size": [1, 1, 1], "global_offset": [0, 0, 0],
        "input_words": [VOCAB], "texel_format": "rgba32_float",
    }), encoding="utf-8")
    bundle = output / "triton-argmax"
    harness.run([compiler, "--emit-native-device-bundle", config, "--device-mlir",
                 args.triton_argmax_mlir.resolve(), "-o", bundle])
    fragment = bundle / "kernels/kernel_1000.hlsl"
    kernels.append(f"fused lfm2_argmax_triton {fragment.as_posix()} 4 4 1 1 0 {VOCAB} 4 8192")

graph = onnx.load(str(model_path), load_external_data=False).graph
inputs = [item.name for item in graph.input]
outputs = [item.name for item in graph.output]

session = Session(harness, "lfm2", host, kernels)


def words_line(pointer, words):
    session.lines.append(f"words {pointer.key:x} {len(words)} " + " ".join(f"{word:x}" for word in words))


ids = session.buffer(2)
positions = session.buffer(2)
mask = session.buffer(2 * PITCH)
words_line(mask, [1, 0] * PITCH)
logits = session.buffer(VOCAB)
selected = session.buffer(4) if args.triton_argmax_mlir else None
conv = {}
caches = {}
for name in inputs:
    if name.startswith("past_conv."):
        layer = name.split(".")[1]
        past = session.buffer(2048 * 3, poison=False)
        session.lines.append(f"fill {past.key:x} 0")
        conv[layer] = (past, session.buffer(2048 * 3))
    elif name.startswith("past_key_values."):
        caches[name[len("past_key_values."):]] = session.buffer(8 * PITCH * 64)
assert len(conv) == 10 and len(caches) == 12, (len(conv), len(caches))

sequence = PROMPT + REPLY[:-1]
saved = []
selected_files = []
for step, token in enumerate(sequence):
    past = step
    if selected and step >= len(PROMPT):
        session.lines.append(f"copy {selected.key:x} {ids.key:x} 0 0 4")
    else:
        words_line(ids, [token, 0])
    words_line(positions, [step, 0])
    statuses = []
    for index, name in enumerate(inputs):
        if name == "input_ids":
            statuses.append(session.bind(0, index, ids))
        elif name == "position_ids":
            statuses.append(session.bind(0, index, positions))
        elif name == "attention_mask":
            statuses.append(session.bind(0, index, mask, past + 1, PITCH))
        elif name.startswith("past_conv."):
            statuses.append(session.bind(0, index, conv[name.split(".")[1]][0]))
        else:
            statuses.append(session.bind(0, index, caches[name[len("past_key_values."):]], past, PITCH))
    for index, name in enumerate(outputs):
        if name == "logits":
            statuses.append(session.bind(1, index, logits))
        elif name.startswith("present_conv."):
            statuses.append(session.bind(1, index, conv[name.split(".")[1]][1]))
        else:
            statuses.append(session.bind(1, index, caches[name[len("present."):]], past + 1, PITCH))
    assert statuses == [0] * len(statuses), statuses
    assert session.run() == 0, step
    saved.append(session.save(logits, VOCAB, f"logits{step}"))
    if selected and step >= len(PROMPT) - 1:
        session.lines.append(f"dispatch lfm2_argmax_triton 2 {logits.key:x} {selected.key:x}")
        selected_files.append(session.save(selected, 1, f"selected{step}"))
    # The Host feeds every conv state back with one buffer copy.
    for past_conv, present_conv in conv.values():
        session.lines.append(f"copy {present_conv.key:x} {past_conv.key:x} 0 0 {2048 * 3 * 4}")
print(f"interpreted {len(sequence)} runs in {time.perf_counter() - started:.0f} s")
if args.rms_norm_device_variant:
    for kernel in ("rms_norm_square_sum", "rms_norm_weighted"):
        count = sum(line.startswith(f"dispatch {kernel} ") for line in session.lines)
        assert count == 33 * len(sequence), (kernel, count)
        print(f"triton_rms_norm kernel={kernel} dispatches={count}")
session.execute()
print(f"executed in {time.perf_counter() - started:.0f} s")
native = np.stack([np.frombuffer(path.read_bytes(), np.float32) for path in saved])
assert np.isfinite(native).all()
if selected:
    actual = [struct.unpack("<I", selected_file.read_bytes())[0]
              for selected_file in selected_files]
    assert actual == REPLY, ("triton_argmax", actual)
    print(f"triton_argmax_tokens={actual}")


def ort_logits(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    reference = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    state = {}
    for item in reference.get_inputs():
        if item.name.startswith("past_conv"):
            state[item.name] = np.zeros((1, 2048, 3), np.float32)
        elif item.name.startswith("past_key_values"):
            state[item.name] = np.zeros((1, 8, 0, 64), np.float32)
    names = [item.name for item in reference.get_outputs()]
    rows = []
    for step, token in enumerate(sequence):
        feed = dict(state)
        feed["input_ids"] = np.array([[token]], np.int64)
        feed["attention_mask"] = np.ones((1, step + 1), np.int64)
        feed["position_ids"] = np.array([[step]], np.int64)
        results = dict(zip(names, reference.run(names, feed)))
        for name in state:
            state[name] = results[
                name.replace("past_conv", "present_conv") if name.startswith("past_conv")
                else name.replace("past_key_values", "present")
            ]
        rows.append(results["logits"][0, -1])
    return np.stack(rows)


shipped = ort_logits(str(model_path))
full = onnx.load(str(model_path))
for node in full.graph.node:
    if node.op_type == "MatMulNBits":
        for attribute in node.attribute:
            if attribute.name == "accuracy_level":
                attribute.i = 0
floating = ort_logits(full.SerializeToString())
del full

first = len(PROMPT) - 1
for name, logits_ in (("native", native), ("ort-acc4", shipped), ("ort-fp32", floating)):
    tokens = np.argmax(logits_[first:], axis=-1).tolist()
    assert tokens == REPLY, (name, tokens)
to_float = np.abs(native - floating).max(axis=-1)
to_shipped = np.abs(native - shipped).max(axis=-1)
float_to_shipped = np.abs(floating - shipped).max(axis=-1)
margins = [float(np.sort(row)[-1] - np.sort(row)[-2]) for row in native[first:]]
print("max |native - ORT fp32| per run: " + " ".join(f"{value:.3g}" for value in to_float))
print("max |native - ORT acc4| per run: " + " ".join(f"{value:.3g}" for value in to_shipped))
print("max |ORT fp32 - ORT acc4| per run: " + " ".join(f"{value:.3g}" for value in float_to_shipped))
print(f"smallest top-2 margin of the reply: {min(margins):.3g}")
assert to_float.max() <= LOGIT_TOLERANCE, to_float.max()
print(
    f"lfm2_real_onnx=passed runs={len(sequence)} reply_tokens={len(REPLY)} "
    f"max_logit_error_fp32={to_float.max():.3g} max_logit_error_acc4={to_shipped.max():.3g} "
    f"seconds={time.perf_counter() - started:.0f}"
)
