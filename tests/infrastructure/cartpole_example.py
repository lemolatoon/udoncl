"""Build the CartPole example (examples/cartpole) and check its exhibit.

The example is configured as a user CMake project on the trained policy of
the cartpole-policy test. Its generated binding must be UdonclCartpoleBinding
with the members the README describes: the synchronous initialize and
dispose exports, the asynchronous run, the observation write and the
asynchronous logits read. Without Unity, the U# exhibit
(examples/cartpole/unity) must call only members the binding declares, mark
its command in flight before each Start* call (which may send the
completion event before it returns), and ship the UdonSharp program asset
of its script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
EXHIBIT = ROOT / "examples/cartpole/unity"
# The script GUID of UdonSharpProgramAsset in com.vrchat.worlds
# (Integrations/UdonSharp/Editor/UdonSharpProgramAsset.cs.meta).
UDONSHARP_PROGRAM_ASSET_SCRIPT = "c333ccfdd0cbdbc4ca30cef2dd6e6b9b"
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


def check_exhibit(binding):
    script = (EXHIBIT / "CartPoleExhibit.cs").read_text(encoding="utf-8")
    assert "public class CartPoleExhibit : UdonSharpBehaviour" in script
    assert "private UdonclCartpoleBinding binding;" in script
    members = set(re.findall(r"public (?:const int|[\w\[\]]+) (\w+)\b", binding))
    called = set(re.findall(r"\bbinding\.(\w+)\(", script))
    constants = set(re.findall(r"\bUdonclCartpoleBinding\.(\w+)\b", script))
    missing = sorted((called | constants) - members)
    assert not missing, missing
    assert set(MEMBERS) <= called, sorted(set(MEMBERS) - called)
    # Each Start* call follows the mark of its operation, and only a failed
    # call clears the mark again.
    for call, mark in [("StartRun", "RunningModel"), ("StartReadLogits", "ReadingLogits")]:
        pattern = (
            rf"pendingOperation = {mark};\n\s+status = binding\.{call}\(.*\);\n"
            r"\s+if \(status != UdonclCartpoleBinding\.StatusSuccess\)\n\s+\{\n"
            r"\s+pendingOperation = NoOperation;"
        )
        assert re.search(pattern, script), call
    assert len(re.findall(r"\bbinding\.Start\w+\(", script)) == 2


def meta_guid(path):
    meta = path.with_name(path.name + ".meta").read_text(encoding="utf-8")
    return re.search(r"^guid: (\w+)$", meta, re.MULTILINE).group(1)


def check_program_asset():
    # UdonSharp adds a behaviour to a GameObject only through a program asset
    # whose sourceCsScript is the script.
    text = (EXHIBIT / "CartPoleExhibit.asset").read_text(encoding="utf-8")
    assert f"m_Script: {{fileID: 11500000, guid: {UDONSHARP_PROGRAM_ASSET_SCRIPT}, type: 3}}" in text
    script = meta_guid(EXHIBIT / "CartPoleExhibit.cs")
    assert f"sourceCsScript: {{fileID: 11500000, guid: {script}, type: 3}}" in text, script
    assert re.search(r"^  m_Name: CartPoleExhibit$", text, re.MULTILINE), text[:400]
    meta = (EXHIBIT / "CartPoleExhibit.asset.meta").read_text(encoding="utf-8")
    assert "mainObjectFileID: 11400000" in meta
    assert meta_guid(EXHIBIT / "CartPoleExhibit.asset") != script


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
    binding = check_binding(artifact)
    check_exhibit(binding)
    check_program_asset()
    print(f"cartpole_example=valid artifact={artifact}")


if __name__ == "__main__":
    main()
