"""Build the C fixture exercised by the Unity SDK VM tests."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS / "infrastructure"))
from unity_artifact import compile_unity_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--clang", required=True, type=Path)
    parser.add_argument("--include", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--udonlibc-include", action="append", default=[])
    parser.add_argument("--definition", action="append", default=[])
    parser.add_argument("--link-library", action="append", default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="artifact-", dir=output))
    module = run / "host.bc"
    subprocess.run(
        [args.clang, "-target", "spir-unknown-unknown", "-std=c11", "-nostdlibinc",
         "-Xclang", "-fdefault-calling-conv=cdecl", "-O1", "-fno-inline",
         "-fno-discard-value-names", "-fomit-frame-pointer", "-ffp-contract=off",
         "-emit-llvm", "-c", f"-I{args.include}",
         *(f"-I{path}" for path in args.udonlibc_include),
         *(f"-D{definition}" for definition in args.definition),
         TESTS / "unity/host-semantics/host.c", "-o", module],
        check=True,
    )
    artifact = run / "bundle"
    link_options = [argument for library in args.link_library
                    for argument in ("--host-link-library", library)]
    result = compile_unity_artifact(args.compiler, artifact, "--host-llvm", module,
                                    *link_options)
    if result.returncode:
        print(result.stdout, file=sys.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["ready_for_unity"] or not (artifact / manifest["program"]["assembly"]).is_file():
        raise SystemExit(f"Unity Host fixture is incomplete: {artifact}")
    pointer = run / "artifact-path.txt"
    pointer.write_text(str(artifact), encoding="utf-8")
    pointer.replace(output / pointer.name)


if __name__ == "__main__":
    main()
