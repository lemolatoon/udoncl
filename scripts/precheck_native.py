"""Provision Native Device reference dependencies in a commit worker's build."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def prepare_native_reference_tests(root: Path, build: Path):
    """Return CMake options and the required Triton test capabilities."""
    setup = root / "scripts"
    ort_lock = root / "cmake/onnxruntime-test-lock.json"
    onnx_requirements = setup / "requirements-native-onnx.txt"
    triton_requirements = setup / "requirements-native-triton-cpu.txt"
    triton_lock = root / "cmake/triton-lock.json"
    local_triton = sys.platform == "linux"
    inputs = [ort_lock, onnx_requirements]
    if local_triton:
        inputs += [triton_requirements, triton_lock]
    key = hashlib.sha256(b"\0".join(path.read_bytes() for path in inputs))
    prefix = build / "native-reference" / key.hexdigest()[:16]

    def run(command):
        subprocess.run([str(part) for part in command], cwd=root, check=True)

    ort = prefix / "onnxruntime"
    installer = [sys.executable, setup / "install_onnxruntime_test.py", "--prefix", ort]
    run(installer)
    run([*installer, "--check"])
    environment = prefix / "python"
    relative_python = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    python = environment / relative_python
    if not python.is_file():
        run([sys.executable, "-m", "venv", "--system-site-packages", environment])
    requirements = [python, "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-input", "-r", onnx_requirements]
    if local_triton:
        triton_version = json.loads(triton_lock.read_text(encoding="utf-8"))["version"]
        requirements += ["-r", triton_requirements, f"triton=={triton_version}"]
    run(requirements)

    options = [
        "-DUDONCL_ENABLE_NATIVE_ONNX_TESTS=ON",
        f"-DUDONCL_ONNXRUNTIME_TEST_ROOT={ort.as_posix()}",
        f"-DPython3_EXECUTABLE={python.as_posix()}",
    ]
    if local_triton:
        options += ["-DUDONCL_TEST_TRITON_PYTHON=ON",
                    f"-DUDONCL_TRITON_PYTHON_EXECUTABLE={python.as_posix()}"]
        return options, True, True

    triton_python = os.environ.get("UDONCL_TRITON_PYTHON_EXECUTABLE", "")
    wsl = os.environ.get("UDONCL_TRITON_WSL_DISTRIBUTION", "")
    if wsl and not triton_python:
        raise RuntimeError("Set the Triton reference Python path for the selected WSL distribution")
    if triton_python:
        options += [f"-DUDONCL_TRITON_PYTHON_EXECUTABLE={triton_python}",
                    f"-DUDONCL_TRITON_WSL_DISTRIBUTION={wsl}"]
    else:
        print("Native Triton Python reference requires an explicitly configured interpreter on Windows",
              flush=True)
    return options, False, bool(triton_python)
