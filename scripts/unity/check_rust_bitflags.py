"""Validate the optional Rust bitflags Unity artifact on the SDK's Udon VM.

Build the rust-bitflags-unity-library target first. Configure UNITY_EDITOR_PATH
and UDONCL_UNITY_TEST_PROJECT as for the repository's Unity tests, and install
uvx. Example from the checkout:

    python scripts/unity/check_rust_bitflags.py --artifact build/rust-bitflags/artifact --output build/rust-bitflags-vm

The command copies the seed project and current UdonCL package to a fresh
temporary Editor project, then stages one opt-in EditMode test. It starts and
selects only that Editor in its private MCP registry and waits for readiness.
It keeps raw test, console and Editor logs in the new output directory, stops
its Editor and removes its project even when the test fails. The seed and
artifact are read-only. Readiness and transport errors exit nonzero.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from editor import editor_state, run_command, wait_for_console
from precheck_service import configured_unity
from precommit import (
    MCP_SOURCE,
    McpClient,
    _create_windows_kill_job,
    remove_tree_with_retry,
    start_unity_tests,
    stop_unity_process,
    unity_console_messages,
    wait_for_status,
    wait_for_test_job,
)
from unity_ci import TEST_ASSEMBLY

PACKAGE = "com.lemolatoon.udoncl"
TEST = (
    "Lemolatoon.Udoncl.Editor.Tests.RustBitflagsArtifactTests."
    "ToggleModeExecutesOnSdkUdonVm"
)


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def stage_project(project: Path, template: Path) -> None:
    for name in ("Assets", "Packages", "ProjectSettings"):
        ignore = shutil.ignore_patterns(PACKAGE) if name == "Packages" else None
        shutil.copytree(template / name, project / name, ignore=ignore)

    # The seed uses a relative package location in a different checkout. Embed
    # the current sources in this copy so staging tests cannot change that
    # checkout or the template.
    package_path = project / "Packages" / PACKAGE
    shutil.copytree(ROOT / "unity" / "Packages" / PACKAGE, package_path)
    fixture = ROOT / "tests/unity/rust_bitflags/RustBitflagsArtifactTests.cs"
    shutil.copy2(fixture, package_path / "Tests" / "Editor" / fixture.name)

    manifest_path = project / "Packages/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    manifest["dependencies"].pop(PACKAGE, None)
    testables = manifest.setdefault("testables", [])
    if PACKAGE not in testables:
        testables.append(PACKAGE)
    write_json(manifest_path, manifest)

    lock_path = project / "Packages/packages-lock.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
        lock["dependencies"].pop(PACKAGE, None)
        write_json(lock_path, lock)


def execute_test(project: Path, unity: Path, uvx: str, artifact: Path, output: Path):
    registry = output / "mcp-status"
    registry.mkdir()
    environment = os.environ.copy()
    environment.update(
        UNITY_MCP_STATUS_DIR=str(registry),
        UNITY_MCP_TRANSPORT="stdio",
        UDONCL_RUST_BITFLAGS_ARTIFACT=str(artifact),
    )
    if os.name == "nt":
        environment.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="core.longpaths",
            GIT_CONFIG_VALUE_0="true",
        )
    args = [
        str(unity),
        "-batchmode",
        "-force-d3d11" if os.name == "nt" else "-force-vulkan",
        "-projectPath",
        str(project),
        "-executeMethod",
        "MCPForUnity.Editor.McpCiBoot.StartStdioForCi",
        "-logFile",
        str(output / "unity.log"),
    ]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    process = subprocess.Popen(args, env=environment, creationflags=flags)
    job = None
    try:
        if os.name == "nt":
            job = _create_windows_kill_job(process)
        status = wait_for_status(registry, process)
        write_json(output / "bridge.json", status)
        with closing(
            McpClient(
                [uvx, "--from", MCP_SOURCE, "mcp-for-unity", "--transport", "stdio"],
                environment,
                output / "mcp.log",
            )
        ) as client:
            client.initialize()
            found = run_command(client, argparse.Namespace(command="instances"))
            write_json(output / "instances.json", found)
            instances = found["instances"]
            if len(instances) != 1:
                raise RuntimeError("Expected one Editor in the private MCP registry.")
            instance = instances[0].get("id") or instances[0].get("instance_id")
            project_path = instances[0].get("path")
            if not instance or not instance.startswith(project.name + "@"):
                raise RuntimeError("MCP did not select the temporary Editor.")
            if not project_path or Path(project_path).resolve() != project / "Assets":
                raise RuntimeError("MCP project path differs from the temporary project.")
            client.tool("set_active_instance", {"instance": instance})
            wait_for_console(client, instance, 60)
            write_json(output / "ready.json", editor_state(client, instance))
            console_args = argparse.Namespace(
                command="console",
                instance=instance,
                wait=60,
                type=["error", "warning"],
                count=60,
                stacktrace=False,
            )
            write_json(output / "startup-console.json", run_command(client, console_args))
            client.tool("read_console", {"action": "clear"})

            started = start_unity_tests(client, test_names=(TEST,))
            write_json(output / "started.json", started)
            job_id = started.get("data", started)["job_id"]
            result = wait_for_test_job(client, job_id)
            write_json(output / "result.json", result)
            console = run_command(client, console_args)
            write_json(output / "console.json", console)

            report = result.get("data", result)
            tests = (report.get("result") or {}).get("results") or []
            if (
                report.get("status") != "succeeded"
                or len(tests) != 1
                or tests[0].get("fullName") != TEST
                or tests[0].get("state") != "Passed"
            ):
                raise RuntimeError(f"The Rust bitflags SDK VM test failed; see {output / 'result.json'}")
            if any(
                message.get("type", "").lower() in ("error", "exception", "assert")
                for message in unity_console_messages(console)
            ):
                raise RuntimeError(f"Unity reported console errors; see {output / 'console.json'}")
            print(tests[0].get("output", "").strip())
    finally:
        stop_unity_process(process, job)
    print(f"Rust bitflags SDK VM passed; evidence: {output}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    if not (artifact / "manifest.json").is_file():
        parser.error("--artifact must be an existing Unity artifact directory with a manifest.json")
    uvx = shutil.which("uvx")
    if uvx is None:
        parser.error("uvx is required to run the pinned MCP server")
    unity, template = configured_unity(ROOT)
    output = args.output.resolve()
    if output.is_relative_to(template) or output.is_relative_to(artifact):
        parser.error("--output must be outside the test template and artifact")
    output.mkdir(parents=True, exist_ok=False)
    project = Path(tempfile.mkdtemp(prefix="ucl-rust-vm-")).resolve()
    try:
        stage_project(project, template)
        execute_test(project, unity, uvx, artifact, output)
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        remove_tree_with_retry(project)
        (output / "cleanup.txt").write_text(
            "Temporary Editor project removed.\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
