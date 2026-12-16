"""Stage a Unity package with deterministic archives for its examples."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "com.lemolatoon.udoncl"
SOURCE_PACKAGE = ROOT / "unity/Packages" / PACKAGE_NAME
EXAMPLE_DIRECTORY = Path("Editor/Examples")
EXAMPLES = (
    ("saxpy.zip.bytes", "saxpy_demo",
     "cmake-package/saxpy-consumer/udoncl/saxpy-unity-library/artifact"),
    ("onnx-mnist.zip.bytes", "generic_onnx_mnist",
     "cmake-package/onnx-mnist-consumer/udoncl/onnx-mnist/artifact"),
    ("water-md.zip.bytes", "water_md",
     "water-md-example/unity/udoncl/water-md-unity-library/artifact"),
)
# Intermediate MLIR is a compiler diagnostic, not an input of the Unity
# importer. Packaged examples drop it exactly like OMIT_INTERMEDIATE_IR does:
# the top-level .mlir files and the program keys that name them.
INTERMEDIATE_IR_PROGRAM_KEYS = ("ir", "async_ir", "udon_async_ir")


def require_artifact(source: Path) -> None:
    if not (source / "manifest.json").is_file():
        raise SystemExit(
            f"example artifact is missing: {source}; build the compiler, then run "
            "ctest --test-dir <compiler build directory> --output-on-failure -R '^vpm-package$'"
        )


def archive_bytes(source: Path, program_name: str) -> bytes:
    require_artifact(source)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(source.rglob("*"), key=lambda item: item.as_posix()):
            if not path.is_file():
                continue
            if path.is_symlink():
                raise SystemExit(f"example artifact contains a symlink: {path}")
            relative = path.relative_to(source).as_posix()
            if "/" not in relative and relative.endswith(".mlir"):
                continue
            data = path.read_bytes()
            if relative == "manifest.json":
                manifest = json.loads(data.decode("utf-8"))
                manifest["program"]["name"] = program_name
                for key in INTERMEDIATE_IR_PROGRAM_KEYS:
                    manifest["program"].pop(key, None)
                data = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_STORED)
    return output.getvalue()


def staged_package_path(build: Path) -> Path:
    return build / "tests/vpm-package" / PACKAGE_NAME


def ignore_generated_examples(directory: str, names: list[str]) -> set[str]:
    if Path(directory) == SOURCE_PACKAGE / EXAMPLE_DIRECTORY:
        return {name for name in names if name.lower().endswith((".zip.bytes", ".zip.bytes.meta"))}
    return set()


def stage_package(build: Path, output: Path) -> None:
    if output.is_symlink():
        raise SystemExit(f"choose a staging directory instead of a symlink: {output}")
    output = output.resolve()
    if (output == SOURCE_PACKAGE or output in SOURCE_PACKAGE.parents
        or SOURCE_PACKAGE in output.parents):
        raise SystemExit(f"choose a staging path outside the source package: {output}")
    marker = output.with_name(f".{output.name}.generated")
    if output.exists() and not marker.is_file():
        raise SystemExit(f"choose a new path or an existing staged package: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / PACKAGE_NAME
        shutil.copytree(SOURCE_PACKAGE, stage, symlinks=True, ignore=ignore_generated_examples)
        for name, program, artifact in EXAMPLES:
            destination = stage / EXAMPLE_DIRECTORY / name
            destination.write_bytes(archive_bytes(build / "tests" / artifact, program))
            metadata = name + ".meta"
            shutil.copyfile(
                ROOT / "scripts/package-example-metadata" / metadata,
                destination.with_name(metadata),
            )
        if output.exists():
            shutil.rmtree(output)
        stage.rename(output)
        marker.touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/udoncl")
    parser.add_argument(
        "--output",
        type=Path,
        help="Staging directory (default: <build-dir>/tests/vpm-package/com.lemolatoon.udoncl)",
    )
    args = parser.parse_args()
    output = args.output or staged_package_path(args.build_dir)
    stage_package(args.build_dir.resolve(), output)
    print(f"vpm_package=staged path={output.resolve()}")


if __name__ == "__main__":
    main()
