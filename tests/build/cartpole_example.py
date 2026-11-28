"""Build the CartPole example (examples/cartpole) as a Unity library.

The example is configured as a user CMake project on the trained policy of
the cartpole-policy test. Its generated binding must be UdonclCartpoleBinding
with the members the README describes: the synchronous initialize and
dispose exports, the asynchronous run, the observation write and the
asynchronous logits read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
TARGET = "cartpole"
# Member -> its parameter list in the generated binding.
MEMBERS = {
    "TryInitialize": "out int result",
    "StartRun": "UdonSharpBehaviour receiver, string completionEvent",
    "GetRunStatus": "",
    "TryGetRunResult": "out int result",
    "TryWriteObservation": "float[] source",
    "StartReadLogits": (
        "float[] destination, UdonSharpBehaviour receiver, string completionEvent"
    ),
    "GetLastReadbackStatus": "",
    "TryDispose": "out int result",
}


def run(command, timeout):
    subprocess.run([str(part) for part in command], check=True, timeout=timeout)


def build(args):
    binary = args.output.resolve()
    if binary.exists():
        shutil.rmtree(binary)
    binary.mkdir(parents=True)
    run(
        [
            args.cmake, "-S", ROOT / "examples/cartpole", "-B", binary,
            "-G", args.generator, f"-DCMAKE_MAKE_PROGRAM={args.make_program}",
            f"-DCMAKE_PREFIX_PATH={ROOT}",
            f"-DUDONCL_CARTPOLE_ONNX_MODEL={args.model.resolve()}",
            f"-DUDONCLC_EXECUTABLE={args.compiler.resolve()}",
            f"-DUDONCL_OPT_EXECUTABLE={args.optimizer.resolve()}",
            f"-DUDONCL_ONNX_FRONTEND_EXECUTABLE={args.frontend.resolve()}",
            f"-DUDONCL_CLANG_EXECUTABLE={args.clang.resolve()}",
            f"-DUDONCL_LLVM_LINK_EXECUTABLE={args.llvm_link.resolve()}",
        ],
        timeout=600,
    )
    run([args.cmake, "--build", binary, "--target", TARGET], timeout=1800)
    return binary / "udoncl" / TARGET / "artifact"


def check_binding(artifact):
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    program = manifest["program"]
    assert program["name"] == "cartpole", program
    assert program["binding_class"] == "UdonclCartpoleBinding", program
    binding = (artifact / program["binding_source"]).read_text(encoding="utf-8")
    assert "public sealed class UdonclCartpoleBinding : UdonSharpBehaviour" in binding
    for member, parameters in MEMBERS.items():
        pattern = rf"public int {member}\({re.escape(parameters)}\)"
        assert re.search(pattern, binding), (member, parameters)
    assert "public const int StatusBusy = " in binding
    return binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "output", "compiler", "optimizer", "frontend", "clang",
                 "llvm-link"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cmake", required=True)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--make-program", required=True)
    args = parser.parse_args()
    artifact = build(args)
    check_binding(artifact)
    print(f"cartpole_example=valid artifact={artifact}")


if __name__ == "__main__":
    main()
