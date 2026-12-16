"""Build Unity fixtures and run every UdonCL package Editor test in CI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from package_example_artifacts import staged_package_path


TEST_ASSEMBLY = "Udoncl.Editor.Tests"
UNITY_MCP_PACKAGE = "com.coplaydev.unity-mcp"
LOWERING_TEST_CASES = {
    "IntegerLoweringExecutesOnSdkUdonVm": 2,
    "FloatMultiplicationLoweringExecutesOnSdkUdonVm": 1,
    "ControlFlowLoweringExecutesOnSdkUdonVm": 2,
    "FloatArrayLoadStoreLoweringExecutesOnSdkUdonVm": 1,
    "ContinuationFrameSurvivesUdonEventReturnAndResume": 1,
    "TwoAwaitStatesAdvanceAcrossSeparateUdonInvocations": 1,
    "IntegerNarrowingPreservesSignedAndUnsignedWidths": 3,
    "OverlappingByteCopiesKeepTheirSourceValues": 1,
    "MixedHeapFieldsInitializeAndCopyTogether": 1,
    "IndirectAndOutOfLineHostCallsReturnToTheirCaller": 1,
    "VariadicArgumentsPreserveValueAndOrder": 1,
    "OutOfLineCopiesKeepBothObjectArgumentsDistinct": 1,
    "AOnceAllocatedArrayRetainsSeparateCellsAcrossEvents": 1,
    "LibcFormatsAndTerminatesTheOutputBuffer": 1,
    "LibcSortAndSearchUseTheComparator": 1,
    "LibcStreamDeliversFormattedCharacters": 1,
}


def tree_snapshot(root: Path):
    if not root.exists():
        return {}
    snapshot = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        snapshot[relative] = (
            "directory"
            if path.is_dir()
            else hashlib.sha256(path.read_bytes()).hexdigest()
        )
    return snapshot


def executable(path: Path) -> Path:
    candidate = path.with_suffix(".exe") if sys.platform == "win32" else path
    if not candidate.is_file():
        raise SystemExit(f"required compiler tool does not exist: {candidate}")
    return candidate


def run(command, **kwargs):
    print("+", subprocess.list2cmdline([str(item) for item in command]), flush=True)
    return subprocess.run([str(item) for item in command], check=True, **kwargs)


def require_unity_mcp(project: Path):
    manifest_path = project / "Packages/manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Unity project has no Packages/manifest.json: {project}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reference = manifest.get("dependencies", {}).get(UNITY_MCP_PACKAGE)
    embedded = project / "Packages" / UNITY_MCP_PACKAGE / "package.json"
    if not reference and not embedded.is_file():
        raise SystemExit(
            "Unity for MCP is required for the Editor test gate; add "
            f"{UNITY_MCP_PACKAGE} to {manifest_path}"
        )
    print(f"unity_mcp=present package={UNITY_MCP_PACKAGE}")


def require_resolved_unity_mcp(project: Path):
    embedded = project / "Packages" / UNITY_MCP_PACKAGE / "package.json"
    if embedded.is_file():
        print(f"unity_mcp=resolved package={UNITY_MCP_PACKAGE} source=embedded")
        return
    lock_path = project / "Packages/packages-lock.json"
    if not lock_path.is_file():
        raise SystemExit(f"Unity for MCP was not resolved; missing {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    resolved = lock.get("dependencies", {}).get(UNITY_MCP_PACKAGE)
    if not resolved:
        raise SystemExit(
            f"Unity for MCP was not resolved into {lock_path}: {UNITY_MCP_PACKAGE}"
        )
    print(
        f"unity_mcp=resolved package={UNITY_MCP_PACKAGE} "
        f"version={resolved.get('version', 'unknown')}"
    )


def prepare_fixtures(root: Path, build: Path, output: Path) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    lowering = output / "lowering"
    device_fixtures = output / "device-fixtures"
    run([
        "ctest", "--test-dir", build, "--no-tests=error", "--output-on-failure",
        "-R", "^host-semantics-artifact$",
    ])
    host_semantics = Path(
        (build / "tests/host-semantics/artifact-path.txt").read_text(encoding="utf-8")
    )
    lowering.mkdir(parents=True, exist_ok=True)
    optimizer = executable(build / "tools/vrc-opt/udoncl-opt")
    translator = executable(build / "tools/vrc-translate/udoncl-translate")
    fixtures = root / "tests/unity/Inputs"
    for name, pipeline in (
        ("scalar", "--vrc-lower-udonhl-to-udonasm"),
        (
            "continuation",
            "--pass-pipeline=builtin.module("
            "vrc-lower-await-to-continuations,vrc-lower-udonhl-to-udonasm)",
        ),
        ("async-buffer", "--vrc-lower-udonhl-to-udonasm"),
    ):
        lowered = lowering / f"{name}.udonasm.mlir"
        run([optimizer, pipeline, "--verify-each", fixtures / f"{name}.mlir", "-o", lowered])
        run([translator, "--emit-udon-assembly", lowered, "-o", lowering / f"{name}.uasm"])
    artifact_commands = [
        (
            root / "libraries/udonblas/run_device.py",
            device_fixtures / "udonblas-device-run",
        ),
        (
            root / "libraries/udondnn/run_device.py",
            device_fixtures / "udondnn-device-run",
        ),
    ]
    for generator, artifact_output in artifact_commands:
        run(
            [
                sys.executable,
                generator,
                "--build-dir",
                build,
                "--output",
                artifact_output,
            ],
            timeout=1200,
        )
    run(
        [
            sys.executable,
            root / "tests/unity/mnist_reference.py",
            root,
            output / "mnist-reference",
        ],
        timeout=120,
    )
    return {
        "UDONCL_LOWERED_UASM": str((lowering / "scalar.uasm").resolve()),
        "UDONCL_CONTINUATION_UASM": str((lowering / "continuation.uasm").resolve()),
        "UDONCL_DEVICE_FIXTURE_ROOT": str(device_fixtures.resolve()),
        "UDONCL_HOST_SEMANTICS_BUNDLE": str(host_semantics.resolve()),
    }


def prepare_cmake_unity_library(build: Path):
    run(
        [
            "ctest",
            "--test-dir",
            build,
            "--output-on-failure",
            "--no-tests=error",
            "-R",
            "^vpm-package$",
            "-j",
            "1",
        ]
    )
    artifact = (
        build
        / "tests/cmake-package/consumer/udoncl/hello-unity-library/artifact"
    ).resolve()
    required = ("manifest.json", "host.uasm", "display.shader")
    missing = [name for name in required if not (artifact / name).is_file()]
    if missing:
        raise SystemExit(
            f"CMake Unity library artifact is incomplete at {artifact}: {missing}"
        )
    return artifact


def validate_results(results: Path):
    if not results.is_file():
        raise SystemExit(f"Unity did not write test results: {results}")
    test_run = ET.parse(results).getroot()
    total = int(test_run.attrib.get("total", "-1"))
    failed = int(test_run.attrib.get("failed", "-1"))
    passed = int(test_run.attrib.get("passed", "0"))
    skipped = int(test_run.attrib.get("skipped", "0"))
    inconclusive = int(test_run.attrib.get("inconclusive", "0"))
    result = test_run.attrib.get("result", "")
    if (
        total <= 0
        or failed != 0
        or skipped != 0
        or inconclusive != 0
        or passed != total
        or result not in ("Passed", "Success")
    ):
        raise SystemExit(
            "Unity Editor tests "
            f"result={result} total={total} passed={passed} failed={failed} "
            f"skipped={skipped} inconclusive={inconclusive}; inspect {results}"
        )
    lowering = [
        case
        for case in test_run.findall(".//test-case")
        if "UdonVmLoweringLifecycleTests" in case.attrib.get("fullname", "")
    ]
    observed = {
        method: sum(method in case.attrib.get("name", "") for case in lowering)
        for method in LOWERING_TEST_CASES
    }
    nonpassing = [
        case.attrib.get("fullname", case.attrib.get("name", "unknown"))
        for case in lowering
        if case.attrib.get("result") not in ("Passed", "Success")
    ]
    if observed != LOWERING_TEST_CASES or nonpassing:
        raise SystemExit(
            "Unity lowering tests were incomplete or non-passing: "
            f"expected={LOWERING_TEST_CASES} observed={observed} "
            f"nonpassing={nonpassing}; inspect {results}"
        )
    print(f"unity_lowering_tests=passed tests={len(lowering)}")
    return passed


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unity", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=root / "build/udoncl")
    parser.add_argument("--output", type=Path, default=root / "build/unity-ci")
    args = parser.parse_args()
    unity = args.unity.resolve()
    project = args.project.resolve()
    build = args.build_dir.resolve()
    output = args.output.resolve()
    manifest_path = project / "Packages/manifest.json"
    lock_path = project / "Packages/packages-lock.json"
    if not unity.is_file():
        parser.error(f"Unity executable does not exist: {unity}")
    require_unity_mcp(project)
    output.mkdir(parents=True, exist_ok=True)
    generated = project / "Assets/udoncl-generated"
    serialized = project / "Assets/SerializedUdonPrograms"
    generated_before = tree_snapshot(generated)
    serialized_before = tree_snapshot(serialized)
    unity_library = prepare_cmake_unity_library(build)
    fixture_environment = prepare_fixtures(root, build, output)
    results = (output / "editor-test-results.xml").resolve()
    log = (output / "unity.log").resolve()
    manifest_original = manifest_path.read_bytes()
    lock_original = lock_path.read_bytes() if lock_path.is_file() else None
    manifest = json.loads(manifest_original.decode("utf-8"))
    dependencies = manifest.setdefault("dependencies", {})
    dependencies["com.lemolatoon.udoncl"] = (
        "file:" + staged_package_path(build).resolve().as_posix()
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    environment = dict(os.environ)
    environment.update(fixture_environment)
    environment["UDONCL_UNITY_LIBRARY_ARTIFACT"] = str(unity_library)
    try:
        run(
            [
                unity,
                "-batchmode",
                "-force-d3d11",
                "-projectPath",
                project,
                "-runTests",
                "-testPlatform",
                "EditMode",
                "-assemblyNames",
                TEST_ASSEMBLY,
                "-testResults",
                results,
                "-logFile",
                log,
            ],
            env=environment,
            timeout=1200,
        )
        require_resolved_unity_mcp(project)
    finally:
        manifest_path.write_bytes(manifest_original)
        if lock_original is None:
            lock_path.unlink(missing_ok=True)
        else:
            lock_path.write_bytes(lock_original)
    passed = validate_results(results)
    leaked = project / "Library/UdonclLoweringIntegration"
    if leaked.exists():
        raise SystemExit(f"Unity lowering fixture leaked its setup directory: {leaked}")
    generated_after = tree_snapshot(generated)
    serialized_after = tree_snapshot(serialized)
    if generated_after != generated_before or serialized_after != serialized_before:
        raise SystemExit(
            "Unity Editor tests changed lifecycle-managed assets; "
            f"generated entries {len(generated_before)} -> {len(generated_after)}, "
            f"serialized entries {len(serialized_before)} -> {len(serialized_after)}"
        )
    print(f"unity_editor_tests=passed tests={passed} cleanup=passed results={results}")


if __name__ == "__main__":
    main()
