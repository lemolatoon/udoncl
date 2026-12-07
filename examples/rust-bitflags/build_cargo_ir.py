"""Build the Rust bitflags crate with Cargo and publish its LLVM IR."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def find_root_ir(messages, manifest, output_directory):
    artifacts = [
        message
        for line in messages.splitlines()
        if (message := json.loads(line)).get("reason") == "compiler-artifact"
        and Path(message["manifest_path"]).resolve() == manifest
        and message["target"]["kind"] == ["lib"]
        and message["target"]["name"] == "rust_bitflags"
    ]
    if len(artifacts) != 1 or artifacts[0]["fresh"]:
        raise ValueError("expected one newly built rust_bitflags library")

    # Cargo lists the root library's hashed metadata file but not the extra IR.
    metadata = [
        Path(name).resolve()
        for name in artifacts[0]["filenames"]
        if name.endswith(".rmeta")
    ]
    if len(metadata) != 1 or not metadata[0].is_relative_to(output_directory):
        raise ValueError("expected one rust_bitflags .rmeta in the Cargo target directory")
    stem = metadata[0].stem
    if not stem.startswith("librust_bitflags-"):
        raise ValueError(f"unexpected Rust metadata name {metadata[0].name}")
    ir = metadata[0].with_name(stem.removeprefix("lib") + ".ll")
    if not ir.is_file() or not re.search(
        r"^define\s+[^\n]*@toggle_mode\(", ir.read_text(encoding="utf-8"), re.MULTILINE
    ):
        raise ValueError(f"Cargo did not emit the toggle_mode definition in {ir.name}")
    return ir


def build(cargo, manifest, output):
    # Cargo can consider a target fresh after its extra .ll is deleted. Use a
    # private, fresh target directory when the surrounding build requests IR.
    with tempfile.TemporaryDirectory(prefix="cargo-", dir=output.parent) as work:
        work = Path(work).resolve()
        target = work / "target"
        environment = os.environ.copy()
        environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
            ("--emit=llvm-ir", "-Crelocation-model=static")
        )
        result = subprocess.run(
            [
                cargo, "build", "--locked", "--release", "--lib",
                "--message-format=json", "--manifest-path", str(manifest),
                "--target-dir", str(target),
            ],
            cwd=manifest.parent,
            env=environment,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        )
        ir = find_root_ir(result.stdout, manifest, target)
        ir.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cargo", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.cargo, args.manifest.resolve(), args.output.absolute())
    except subprocess.CalledProcessError as error:
        for line in error.stdout.splitlines():
            message = json.loads(line)
            if message.get("reason") == "compiler-message":
                print(message["message"]["rendered"], end="")
        parser.exit(error.returncode, "Cargo could not build the Rust example.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
