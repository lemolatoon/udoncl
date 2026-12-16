
"""Verify package staging works from an archive-free source checkout."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def main():
    root = Path(__file__).resolve().parents[2]
    package_path = Path("unity/Packages/com.lemolatoon.udoncl")
    fixtures = (
        (
            "cmake-package/saxpy-consumer/udoncl/saxpy-unity-library/artifact",
            "saxpy.zip.bytes", "saxpy_demo", "UdonclSaxpyDemoBinding",
        ),
        (
            "cmake-package/onnx-mnist-consumer/udoncl/onnx-mnist/artifact",
            "onnx-mnist.zip.bytes", "generic_onnx_mnist", "UdonclGenericOnnxMnistBinding",
        ),
        (
            "water-md-example/unity/udoncl/water-md-unity-library/artifact",
            "water-md.zip.bytes", "water_md", "UdonclWaterMdBinding",
        ),
    )
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)
        package = target / package_path
        shutil.copytree(
            root / package_path, package,
            ignore=shutil.ignore_patterns("*.zip.bytes", "*.zip.bytes.meta"),
        )
        scripts = target / "scripts"
        shutil.copytree(
            root / "scripts", scripts,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        subprocess.run(
            [sys.executable, scripts / "validate_vpm_package.py", "--source"],
            check=True,
        )
        namespace = "Lemolatoon.Udoncl.Generated"
        for path, _, _, binding in fixtures:
            artifact = target / "compiler-build/tests" / path
            artifact.mkdir(parents=True)
            (artifact / "manifest.json").write_text(json.dumps({
                "program": {
                    "name": "before-packaging", "binding_source": "binding.cs",
                    "binding_class": binding, "binding_namespace": namespace,
                    "ir": "intermediate.mlir",
                }
            }), encoding="utf-8")
            (artifact / "binding.cs").write_text(
                f"namespace {namespace}\n{{\n    public sealed class {binding} {{}}\n}}\n",
                encoding="utf-8",
            )
            (artifact / "intermediate.mlir").write_text("intermediate", encoding="utf-8")
        stage = target / "stage/com.lemolatoon.udoncl"
        command = [
            sys.executable, scripts / "package_example_artifacts.py",
            "--build-dir", target / "compiler-build", "--output", stage,
        ]
        subprocess.run(command, check=True)
        examples = stage / "Editor/Examples"
        for _, archive_name, expected_program, _ in fixtures:
            archive = examples / archive_name
            metadata = archive_name + ".meta"
            assert archive.with_name(metadata).read_text(encoding="utf-8") == (
                scripts / "package-example-metadata" / metadata
            ).read_text(encoding="utf-8")
            with zipfile.ZipFile(archive) as bundle:
                assert set(bundle.namelist()) == {"binding.cs", "manifest.json"}
                program = json.loads(bundle.read("manifest.json"))["program"]
                assert program["name"] == expected_program and "ir" not in program
        subprocess.run(
            [sys.executable, scripts / "validate_vpm_package.py", stage],
            check=True,
        )
        assert not list(package.rglob("*.zip.bytes*"))
        source_zip = package / "Editor/Examples/onnx-mnist.zip.bytes"
        source_zip.write_text("stale ignored developer file", encoding="utf-8")
        extra_zip = source_zip.with_name("leftover.zip.bytes")
        extra_meta = extra_zip.with_name(extra_zip.name + ".meta")
        extra_zip.write_bytes(b"old bytes")
        extra_meta.write_bytes(b"old metadata")
        (stage / "leftover.txt").write_text("stale", encoding="utf-8")
        subprocess.run(command, check=True)
        assert not (stage / "leftover.txt").exists()
        assert not (examples / extra_zip.name).exists(), "stale ZIP copied into package"
        assert not (examples / extra_meta.name).exists(), "stale ZIP metadata copied into package"
        assert extra_zip.read_bytes() == b"old bytes"
        assert extra_meta.read_bytes() == b"old metadata"
        assert source_zip.read_text(encoding="utf-8") == "stale ignored developer file"
        subprocess.run(
            [sys.executable, scripts / "validate_vpm_package.py", stage],
            check=True,
        )

        (examples / "onnx-mnist.zip.bytes").unlink()
        check = subprocess.run(
            [sys.executable, scripts / "validate_vpm_package.py", stage],
            capture_output=True, text=True,
        )
        assert check.returncode and "onnx-mnist.zip.bytes" in check.stderr, check


if __name__ == "__main__":
    main()
