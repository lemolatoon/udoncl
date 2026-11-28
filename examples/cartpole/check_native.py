"""Compare a native Host/Device trace of the compiled CartPole policy with ORT."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/boundary"))
from onnx_native_harness import Harness, Session, as_float, float_words, read_words  # noqa: E402


ABSOLUTE_TOLERANCE = 2e-6
RELATIVE_TOLERANCE = 1e-5


def load_cases(report_path: Path, model_path: Path) -> list[dict]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "udoncl.cartpole-policy.v1":
        raise ValueError(f"unsupported policy report schema in {report_path}")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != report.get("model_sha256"):
        raise ValueError(f"model SHA-256 does not match {report_path}")
    cases = report["oracle_cases"]
    if not cases:
        raise ValueError(f"no oracle cases in {report_path}")
    for index, case in enumerate(cases):
        observation, expected, action = (
            case["observation"], case["logits"], case["action"]
        )
        if (
            len(observation) != 4
            or len(expected) != 2
            or not all(math.isfinite(value) for value in observation + expected)
            or action != int(expected[1] > expected[0])
        ):
            raise ValueError(f"invalid observation, logits, or action in oracle case {index}")
    return cases


def check(
    harness: Harness, model: Path, cases: list[dict]
) -> tuple[float, int]:
    host, kernels, _ = harness.compile_library(model, "cartpole", [])
    session = Session(harness, "cartpole", host, kernels)
    outputs = []
    for index, case in enumerate(cases):
        observation = session.buffer(4, float_words(case["observation"]))
        logits = session.buffer(2)
        if session.bind(0, 0, observation) != 0 or session.bind(1, 0, logits) != 0:
            raise RuntimeError(f"CartPole binding failed for oracle case {index}")
        if session.run() != 0:
            raise RuntimeError(f"CartPole inference failed for oracle case {index}")
        outputs.append(session.save(logits, 2, f"case{index}"))
    session.execute()

    worst_error = 0.0
    ties = 0
    for index, (case, output) in enumerate(zip(cases, outputs, strict=True)):
        actual = [as_float(word) for word in read_words(output)]
        expected = case["logits"]
        if len(actual) != 2:
            raise AssertionError(f"case {index}: expected two logits, got {actual}")
        for logit, (got, want) in enumerate(zip(actual, expected, strict=True)):
            error = abs(got - want)
            bound = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(want)
            if not math.isfinite(got) or error > bound:
                raise AssertionError(
                    f"case {index}, logit {logit}: got {got}, expected {want} ± {bound}"
                )
            worst_error = max(worst_error, error)
        # Apply the exact controller tie rule even when both logits are zero.
        action = int(actual[1] > actual[0])
        if action != case["action"]:
            raise AssertionError(
                f"case {index}: got action {action}, expected {case['action']}; "
                f"logits {actual} vs {expected}"
            )
        ties += expected[0] == expected[1]
    return worst_error, ties


def main() -> None:
    policy_output = ROOT / "build/cartpole-policy"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=policy_output / "cartpole.onnx")
    parser.add_argument("--report", type=Path, default=policy_output / "report.json")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/udoncl")
    parser.add_argument("--output", type=Path, default=ROOT / "build/cartpole-native")
    parser.add_argument("--compiler", type=Path)
    parser.add_argument("--optimizer", type=Path)
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()

    suffix = ".exe" if sys.platform == "win32" else ""
    build = args.build_dir.resolve()
    tools = (
        args.compiler or build / f"tools/vrccl/udonclc{suffix}",
        args.optimizer or build / f"tools/vrc-opt/udoncl-opt{suffix}",
        args.frontend or build / f"tools/onnx-frontend/udoncl-onnx-frontend{suffix}",
        args.runner or build / f"tests/onnx-host-trace{suffix}",
    )
    for path in (*tools, args.model, args.report):
        if not path.is_file():
            parser.error(f"required file does not exist: {path}")

    output = args.output.resolve()
    if any(character.isspace() for character in str(output)):
        parser.error("choose an output path without whitespace for the native trace format")
    cases = load_cases(args.report, args.model)
    output.mkdir(parents=True, exist_ok=True)
    harness = Harness(*(path.resolve() for path in tools), output)
    worst_error, ties = check(harness, args.model.resolve(), cases)
    print(
        f"cartpole_native=passed cases={len(cases)} "
        f"actions={len(cases)} tie_cases={ties} max_abs_error={worst_error:.3g}"
    )


if __name__ == "__main__":
    main()
