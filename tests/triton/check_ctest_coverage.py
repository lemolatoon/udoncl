"""Require Triton tests in a configured native compiler validation build."""

import argparse
import json
from pathlib import Path
import subprocess


CORE_TESTS = {
    "triton-parse-ttir",
    "triton-lower-to-gather",
    "triton-ttir-sdk-consumer",
    "triton-multi-output",
}
PYTHON_TESTS = {"triton-python-export", "triton-python-sdk-consumer"}
FRAGMENT_TESTS = {
    "TritonTest.BudgetedLongRowEmpty",
    "TritonTest.BudgetedLongRowFinalColumnMasked",
    "TritonTest.BudgetedLongRowFinalColumnNaN",
    "TritonTest.BudgetedLongRowPartiallyMaskedFirstStage",
    "TritonTest.BudgetedLongRowRoundsWithinStageError",
    "TritonTest.BudgetedLongRowSingleColumn",
    "TritonTest.LongRowEmpty",
    "TritonTest.LongRowFinalColumnMasked",
    "TritonTest.LongRowFinalColumnNaN",
    "TritonTest.LongRowPartiallyMaskedFirstStage",
    "TritonTest.LongRowRoundsWithinStageError",
    "TritonTest.LongRowSingleColumn",
    "TritonTest.Lfm2ArgMaxIgnoresPadding",
    "TritonTest.Lfm2ArgMaxIncludesLastToken",
    "TritonTest.Lfm2ArgMaxPicksFirstTie",
    "TritonTest.Lfm2ArgMaxPreservesAdjacentOutputLanes",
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
    if args.native_fragment and args.python_frontend:
        required.update({
            "TritonTest.DualOutputMatchesInterpreter",
            "TritonTest.InPlaceUpdatesAndPreservesTail",
        })
    missing = required - enabled
    if missing:
        raise SystemExit("Missing or disabled Triton CTests: " + ", ".join(sorted(missing)))
    print("Triton CTests enabled: " + ", ".join(sorted(required)))


if __name__ == "__main__":
    main()
