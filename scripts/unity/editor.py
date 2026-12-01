"""Inspect an open Unity Editor through MCP for Unity.

Use Python and uvx with the Unity project already open and its MCP for Unity
Stdio session started. uvx runs the repository's pinned MCP server. Instance
discovery uses the default local bridge registry or UNITY_MCP_STATUS_DIR if
the interactive Editor uses a custom registry. Use the intended interactive
project and registry outside the validation workers and template.

From the repository root, list the instances and copy the exact Name@hash of
the intended Editor. Compare its project path when several Editors are open.

    python scripts/unity/editor.py instances
    python scripts/unity/editor.py status --instance MyProject@a1b2c3d4
    python scripts/unity/editor.py console --instance MyProject@a1b2c3d4
    python scripts/unity/editor.py console --instance MyProject@a1b2c3d4 --type warning

All commands are read-only in the Editor and print JSON. Status gives a live
snapshot with MCP's readiness advice. Console polls for readiness for 30
seconds by default and returns recent errors and warnings unless you choose
other types. Individual MCP requests have their own timeouts. A live idle
snapshot marked stale can still be used for the console read when
compilation, reload, import, and tests are all idle.
Console entries are diagnostic output. Transport, targeting, and readiness
failures are reported on stderr and exit with status 1.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time


# Direct invocation puts scripts/unity, rather than scripts, on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precommit import MCP_SOURCE, McpClient


INSTANCES_URI = "mcpforunity://instances"
EDITOR_STATE_URI = "mcpforunity://editor/state"


def read_resource(client, uri):
    result = client.resource(uri)
    if result.get("success") is False:
        detail = result.get("error") or result.get("message") or result
        raise RuntimeError(f"MCP resource {uri} failed: {detail}")
    return result.get("data", result)


def editor_state(client, instance):
    state = read_resource(client, EDITOR_STATE_URI)
    actual_instance = (state.get("unity") or {}).get("instance_id")
    if actual_instance != instance:
        raise RuntimeError(
            f"Expected Unity instance {instance}, got {actual_instance or 'unknown'}"
        )
    return state


def wait_for_console(client, instance, timeout):
    deadline = time.monotonic() + timeout
    while True:
        state = editor_state(client, instance)
        advice = state.get("advice") or {}
        if advice.get("ready_for_tools") is True:
            return
        blockers = advice.get("blocking_reasons")
        compilation = state.get("compilation") or {}
        assets = state.get("assets") or {}
        refresh = assets.get("refresh") or {}
        tests = state.get("tests") or {}
        # The pinned Editor can keep its state timestamp unchanged when idle.
        if blockers == ["stale_status"] and all(
            flag is False
            for flag in (
                compilation.get("is_compiling"),
                compilation.get("is_domain_reload_pending"),
                assets.get("is_updating"),
                refresh.get("is_refresh_in_progress"),
                tests.get("is_running"),
            )
        ):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            reason = ", ".join(blockers or ()) or "readiness unavailable"
            raise TimeoutError(f"Unity Editor {instance} did not become ready: {reason}")
        time.sleep(min(0.5, remaining))


def run_command(client, args):
    if args.command == "instances":
        return read_resource(client, INSTANCES_URI)

    client.tool("set_active_instance", {"instance": args.instance})
    if args.command == "status":
        return editor_state(client, args.instance)

    wait_for_console(client, args.instance, args.wait)
    return client.tool(
        "read_console",
        {
            "action": "get",
            "types": args.type or ["error", "warning"],
            "count": args.count,
            "format": "detailed",
            "include_stacktrace": args.stacktrace,
        },
    )


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("instances", help="List Unity Editors known to this MCP server")
    status = commands.add_parser("status", help="Read Editor state and readiness")
    console = commands.add_parser("console", help="Read recent Editor console entries")
    for command in (status, console):
        command.add_argument("--instance", required=True, help="Exact Unity Name@hash")
    console.add_argument(
        "--type",
        action="append",
        choices=("error", "warning", "log"),
        help="Message type, repeatable (default: error and warning)",
    )
    console.add_argument(
        "--count", type=positive_integer, default=20, help="Maximum entries (default: 20)"
    )
    console.add_argument("--stacktrace", action="store_true", help="Include stack traces")
    console.add_argument(
        "--wait",
        type=positive_integer,
        default=30,
        help="Seconds to poll readiness (default: 30)",
    )
    args = parser.parse_args(argv)
    if args.command != "instances":
        name, _, project_hash = args.instance.rpartition("@")
        if not name or not project_hash:
            parser.error("--instance must be an exact Name@hash from the instances command")
    return args


def main(argv=None):
    args = parse_args(argv)
    uvx = shutil.which("uvx")
    if uvx is None:
        print("Unity MCP: uvx is required to run the pinned MCP server", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="udoncl-unity-editor-") as temporary:
        server_log = Path(temporary) / "mcp.log"
        try:
            with contextlib.closing(
                McpClient(
                    [uvx, "--from", MCP_SOURCE, "mcp-for-unity", "--transport", "stdio"],
                    os.environ.copy(),
                    server_log,
                )
            ) as client:
                client.initialize()
                result = run_command(client, args)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Unity MCP: {error}", file=sys.stderr)
            if server_log.is_file():
                lines = server_log.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[-10:]:
                    print(line, file=sys.stderr)
            return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
