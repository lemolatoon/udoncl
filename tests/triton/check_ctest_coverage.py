"""Require Triton tests in a configured native compiler validation build."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


CORE_TESTS = {
    "triton-parse-ttir",
    "triton-lower-to-gather",
    "triton-ttir-sdk-consumer",
    "triton-multi-output",
}
PYTHON_TESTS = {"triton-python-export", "triton-python-sdk-consumer"}
FRAGMENT_TESTS = {
    "triton-masked-vector-add-execution",
    "triton-row-sum-execution",
    "triton-long-row-sum-execution",
    "triton-dot-execution",
    "triton-tiled-dot-execution",
    "triton-tensor-view-execution",
    "triton-indirect-gather-execution",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--python-frontend", action="store_true")
    parser.add_argument("--native-fragment", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(subprocess.check_output(
        ["ctest", "--test-dir", str(args.build_dir), "--show-only=json-v1"],
        encoding="utf-8",
    ))
    enabled = {
        test["name"]
        for test in manifest["tests"]
        if not any(
            prop["name"] == "DISABLED" and prop["value"]
            for prop in test.get("properties", [])
        )
    }
    required = CORE_TESTS.copy()
    if args.python_frontend:
        required.update(PYTHON_TESTS)
    if args.native_fragment:
        required.update(FRAGMENT_TESTS)
        if sys.platform == "win32":
            required.add("triton-lfm2-argmax-execution")
    missing = required - enabled
    if missing:
        raise SystemExit("Missing or disabled Triton CTests: " + ", ".join(sorted(missing)))
    print("Triton CTests enabled: " + ", ".join(sorted(required)))


if __name__ == "__main__":
    main()
