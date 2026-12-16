"""Compile the real LFM2 chat example (examples/lfm2-chat) to Udon.

usage: lfm2_chat_unity_library.py --root ROOT --project-build BUILD
                                  --output OUTPUT --cmake CMAKE
                                  --generator GENERATOR
                                  --make-program MAKE_PROGRAM --clang CLANG
                                  --llvm-link LLVM_LINK
                                  --onnx-frontend FRONTEND

The example is configured as an external project against the installed
UdonCL SDK, with the pinned LFM2.5-1.2B-JP q4 model and tokenizer from the
model cache (scripts/fetch_lfm2_onnx.py, scripts/fetch_lfm2_tokenizer.py)
at its default capacity of 32768 tokens. Building its Unity library runs
the whole udonclc pipeline on the real Host: the ONNX Host library, the
chat Host C, Device lowering of every library and synthesized kernel, and
Udon assembly. The test fails if any of it stops compiling; it does not
run the artifact (lfm2-real-onnx-native checks the model's numbers).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
for name in ("root", "project-build", "output", "cmake", "generator",
             "make-program", "clang", "llvm-link", "onnx-frontend"):
    parser.add_argument(f"--{name}", required=True)
parser.add_argument("--triton-argmax-mlir", type=Path)
args = parser.parse_args()
root = Path(args.root).resolve()
output = Path(args.output).resolve()
if output.exists():
    shutil.rmtree(output)
output.mkdir(parents=True)
started = time.perf_counter()


def run(command, timeout):
    result = subprocess.run([str(item) for item in command], text=True,
                            capture_output=True, timeout=timeout)
    if result.returncode:
        raise AssertionError((command, result.stdout[-20000:],
                              result.stderr[-20000:]))
    return result.stdout


def fetcher(name):
    spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


onnx_fetch = fetcher("fetch_lfm2_onnx")
tokenizer_fetch = fetcher("fetch_lfm2_tokenizer")
model = Path(onnx_fetch.ensure(onnx_fetch.default_cache()))
tokenizer = Path(tokenizer_fetch.ensure(tokenizer_fetch.default_cache()))
# Embedding, Layers 4/8/12/16, and final RMSNorm of the pinned graph.
capture_sites = {0: 251, 87: 234, 170: 234, 264: 234, 358: 4107, 360: 218}

sdk = output / "sdk"
run([args.cmake, "--install", Path(args.project_build).resolve(),
     "--prefix", sdk, "--component", "UdonCLCompiler"], timeout=600)
suffix = ".exe" if Path(args.clang).suffix == ".exe" else ""
example = output / "ex"
run([
    args.cmake, "-S", root / "examples/lfm2-chat", "-B", example,
    "-G", args.generator,
    f"-DCMAKE_MAKE_PROGRAM={args.make_program}",
    f"-DCMAKE_PREFIX_PATH={sdk.as_posix()}",
    f"-DUDONCLC_EXECUTABLE={(sdk / 'bin' / ('udonclc' + suffix)).as_posix()}",
    f"-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve().as_posix()}",
    f"-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve().as_posix()}",
    f"-DUDONCL_ONNX_FRONTEND_EXECUTABLE={Path(args.onnx_frontend).resolve().as_posix()}",
    f"-DUDONCL_LFM2_ONNX_MODEL={model.as_posix()}",
    f"-DUDONCL_LFM2_TOKENIZER_DIRECTORY={tokenizer.as_posix()}",
    "-DUDONCL_LFM2_CAPTURE_DISPATCH_SITES=" + ";".join(map(str, capture_sites)),
    *([f"-DUDONCL_LFM2_TRITON_ARGMAX_MLIR={args.triton_argmax_mlir.resolve().as_posix()}"]
      if args.triton_argmax_mlir else []),
], timeout=1800)
print(f"configured in {time.perf_counter() - started:.0f} s")
run([args.cmake, "--build", example, "--target", "lfm2-chat"], timeout=1800)

artifact = example / "udoncl/lfm2-chat/artifact"
assembly = artifact / "host.uasm"
assert assembly.is_file() and assembly.stat().st_size > 0, assembly
assert (artifact / "display.shader").is_file()
binding = (artifact / "binding.cs").read_text(encoding="utf-8")
assert "TryObserveAwaitedWordReadback(" in binding
completion = binding.split("private void CompleteAsyncCommandReadback(", 1)[1]
completion = completion.split("private void FinishAsyncCommand(", 1)[0]
assert completion.index("wordReadbackObserver.SendCustomEvent(") < completion.index(
    "FinishAsyncCommand(StatusSuccess)"
)
manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
assert manifest["ready_for_unity"] is True
assert manifest["program"]["texel_format"] == "rgba32_float", manifest["program"]
host = assembly.read_text(encoding="utf-8")
assert host.count("PUSH, __udoncl_capture_dispatch_enabled\n") == len(capture_sites)
blit = (
    'EXTERN, "VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_'
    'UnityEngineRenderTexture_UnityEngineMaterial__SystemVoid"'
)
for site, kernel in capture_sites.items():
    assert manifest["dispatch_materials"][site]["kernel_id"] == kernel
    assert f".export __udoncl_capture_dispatch_target_{site}\n" in host
    draws = [
        f"PUSH, __udoncl_target_dispatch_material_{site}",
        f"PUSH, __udoncl_dispatch_material_{site}",
        blit,
        "PUSH, __udoncl_capture_dispatch_enabled",
        r"JUMP_IF_FALSE, 0x[0-9A-Fa-f]+",
        f"PUSH, __udoncl_target_dispatch_material_{site}",
        f"PUSH, __udoncl_capture_dispatch_target_{site}",
        "PUSH, __udoncl_capture_dispatch_material",
        blit,
    ]
    pattern = "\n        ".join(
        line if line.startswith("JUMP_IF_FALSE") else re.escape(line) for line in draws
    )
    assert re.search(pattern, host), (site, kernel)
exports = {entry["public_name"] for entry in manifest["exports"]}
assert exports == {
    "Initialize", "BeginMessage", "ContinueMessage", "Generate",
    "ReadStreamedText", "ReadGeneratedTokens", "ReadConversationTokens",
    "RestoreConversation", "Dispose",
}, exports
kernels = manifest["device"]["kernels"]
names = {kernel["name"] for kernel in kernels}
# The rotary caches are gathered by the axis-0 Gather (128000 rows of 32
# words), and the embedding by GatherBlockQuantized.
argmax = "lfm2_argmax_triton" if args.triton_argmax_mlir else "lfm2_argmax"
for name in ("udononnx_gather_axis0_f32", "udononnx_gather_block_quantized_q4", argmax):
    assert name in names, (name, sorted(names))
for kernel in kernels:
    assert (artifact / kernel["shader"]).is_file(), kernel["shader"]
# Every static tensor payload is stored once. The tied embedding is two
# initializers with the same 64 MiB of packed weights (the
# GatherBlockQuantized table and the lm_head MatMulNBits weight); one
# resource serves both, which takes the static payloads from 795 MiB to
# 731 MiB.
static_tensors = manifest["static_tensors"]
hashes = [tensor["sha256"] for tensor in static_tensors]
assert len(set(hashes)) == len(hashes), "a static tensor payload is stored twice"
assert sorted(tensor["id"] for tensor in static_tensors) == list(range(len(static_tensors)))
static_bytes = sum(tensor["byte_length"] for tensor in static_tensors)
assert static_bytes <= 740 * 2**20, static_bytes
print(
    f"lfm2_chat_unity_library=passed kernels={len(kernels)} "
    f"static_tensors={len(static_tensors)} static_bytes={static_bytes} "
    f"host_uasm_bytes={assembly.stat().st_size} "
    f"seconds={time.perf_counter() - started:.0f}"
)
