"""Run the trained CartPole policy against its report through Native Host AOT."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    policy = ROOT / "build/cartpole-policy"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=policy / "cartpole.onnx")
    parser.add_argument("--report", type=Path, default=policy / "report.json")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/udoncl")
    parser.add_argument("--output", type=Path, default=ROOT / "build/cartpole-native")
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    suffix = ".exe" if sys.platform == "win32" else ""
    runner = args.runner or args.build_dir / "tests/native/onnx" / f"native-onnx-test{suffix}"
    if not runner.is_file():
        parser.error(
            f"missing {runner}. Build native-onnx-test with "
            "UDONCL_ENABLE_NATIVE_ONNX_TESTS=ON."
        )
    for path in (args.model, args.report):
        if not path.is_file():
            parser.error(f"required file does not exist: {path}")

    environment = os.environ.copy()
    environment["UDONCL_CARTPOLE_TEST_MODEL"] = str(args.model.resolve())
    environment["UDONCL_CARTPOLE_TEST_REPORT"] = str(args.report.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            str(runner.resolve()),
            "--gtest_filter=CartPoleTest.MatchesTrainedPolicy",
            "--gtest_fail_if_no_test_selected",
            f"--gtest_output=json:{args.output.resolve() / 'result.json'}",
        ],
        env=environment,
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
