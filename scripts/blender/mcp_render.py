r"""Inspect or render saved Blender files over a local Blender MCP.

Install scripts/blender/requirements.txt into a Python 3.11+ environment and
provide a Blender 4.2+ executable compatible with the file. Select the
executable and source/output roots explicitly. Each request launches a
separate headless instance with automatic script execution disabled.

    python scripts/blender/mcp_render.py --blender /opt/blender/blender \
        --source-root ./art --output-root /tmp/model-review inspect chairs.blend
    python scripts/blender/mcp_render.py --blender /opt/blender/blender \
        --source-root ./art --output-root /tmp/model-review \
        render chairs.blend first-pass --object "Reading Chair" --size 768

For another MCP client, replace the subcommand with `serve` and connect on
stdio. The client initializes the session before calling a tool. Inspect
reports object names, versions and materials. Render writes four views and a
manifest in a new output subdirectory. The studio treats the object's local
+Y as front. The source file is never saved. Errors report rejected paths,
unavailable Blender, missing objects or render failures. The render directory
is retained on failure with a Blender log when available.
"""

import argparse
import asyncio
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Annotated

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP
from pydantic import Field


def within(root: Path, requested: str) -> Path:
    relative = Path(requested)
    if relative.is_absolute() or relative.anchor:
        raise ValueError("Use a relative path inside the configured root.")
    path = (root / relative).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("The requested path must stay inside the configured root.")
    return path


class HeadlessBlender:
    """Run only the repository's inspection and render worker."""

    def __init__(self, executable: Path, source: Path, output: Path):
        self.executable = executable.resolve(strict=True)
        self.source = source.resolve(strict=True)
        self.output = output.resolve()
        if not self.executable.is_file() or not self.source.is_dir():
            raise ValueError("Expected a Blender executable and a source directory.")
        if self.output.is_relative_to(self.source) or self.source.is_relative_to(self.output):
            raise ValueError("Use disjoint source and output roots.")
        self.output.mkdir(parents=True, exist_ok=True)

    def run(self, operation: str, blend: str, output: Path, **options) -> dict:
        input_file = within(self.source, blend)
        if input_file.suffix.lower() != ".blend" or not input_file.is_file():
            raise ValueError(f"No Blender file: {blend}")
        with tempfile.TemporaryDirectory(prefix="udoncl-blender-") as temp:
            request = Path(temp) / "request.json"
            response = Path(temp) / "response.json"
            request.write_text(
                json.dumps({"operation": operation, "output": str(output), **options}),
                encoding="utf-8",
            )
            command = [
                str(self.executable), "--background", "--factory-startup",
                "--disable-autoexec", str(input_file), "--python-exit-code", "1",
                "--python", str(Path(__file__).with_name("render_worker.py")),
                "--", str(request), str(response),
            ]
            log = output / "blender.log" if operation == "render" else Path(temp) / "blender.log"
            timeout = 1800 if operation == "render" else 60
            with log.open("wb") as log_stream:
                try:
                    done = subprocess.run(
                        command, stdin=subprocess.DEVNULL, stdout=log_stream,
                        stderr=subprocess.STDOUT, timeout=timeout, check=False,
                    )
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError(f"Blender {operation} timed out after {timeout} seconds.") from error
            if done.returncode or not response.is_file():
                excerpt = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                raise RuntimeError("Blender failed:\n" + "\n".join(excerpt))
            result = json.loads(response.read_text(encoding="utf-8"))
            if Path(result["file"]).resolve() != input_file:
                raise RuntimeError(f"Blender did not open the requested file: {input_file}")
            return result


def serve(args: argparse.Namespace) -> None:
    blender = HeadlessBlender(args.blender, args.source_root, args.output_root)
    server = FastMCP("udoncl-blender-render", log_level="WARNING")

    @server.tool()
    def inspect_blend(blend: str) -> dict:
        """Report mesh objects in a saved file relative to the source root."""
        return blender.run("inspect", blend, blender.output)

    @server.tool()
    def render_blend(
        blend: str,
        destination: str,
        objects: Annotated[list[str], Field(min_length=1, max_length=50)],
        size: Annotated[int, Field(ge=256, le=2048)] = 768,
    ) -> dict:
        """Render four views per selected mesh into a new relative directory."""
        output = within(blender.output, destination)
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise ValueError(f"Choose a new render directory: {destination}") from error
        return blender.run("render", blend, output, objects=objects, size=size)

    server.run(transport="stdio")


async def run_client(args: argparse.Namespace) -> dict:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[
            str(Path(__file__).resolve()), "--blender", str(args.blender.resolve()),
            "--source-root", str(args.source_root.resolve()),
            "--output-root", str(args.output_root.resolve()), "serve",
        ],
    )
    tool_args = {"blend": args.blend}
    if args.action == "render":
        tool_args.update(destination=args.destination, objects=args.object, size=args.size)
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(minutes=31)) as session:
            await session.initialize()
            result = await session.call_tool(f"{args.action}_blend", tool_args)
    if result.isError:
        raise RuntimeError("\n".join(item.text for item in result.content if item.type == "text"))
    if result.structuredContent is not None:
        return result.structuredContent
    return json.loads(next(item.text for item in result.content if item.type == "text"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("serve")
    modes.add_parser("inspect").add_argument("blend")
    render = modes.add_parser("render")
    render.add_argument("blend")
    render.add_argument("destination")
    render.add_argument("--object", action="append", required=True)
    render.add_argument("--size", type=int, default=768)
    args = parser.parse_args()
    if args.action == "serve":
        serve(args)
    else:
        try:
            print(json.dumps(asyncio.run(run_client(args)), indent=2, ensure_ascii=True))
        except (OSError, RuntimeError, asyncio.TimeoutError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
