import subprocess
import sys
from pathlib import Path


optimizer = Path(sys.argv[1])
source = Path(sys.argv[2])
command = [
    optimizer,
    "--vrc-discover-static-device-resources",
    "--vrc-propagate-device-resource-provenance",
    source,
]


def run():
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout


first = run()
second = run()
assert first == second
rerun = subprocess.run(
    command[:-1] + ["--vrc-propagate-device-resource-provenance", source],
    text=True,
    capture_output=True,
)
assert rerun.returncode == 0, (rerun.stdout, rerun.stderr)
assert rerun.stdout == first
assert "vrc.static_device_resource_provenance" in first
assert "discovery_schema_version = 1 : i32" in first
assert first.count("vrc.static_device_argument_provenance") == 1, first
assert first.count("vrc.static_device_function_result_provenance") == 2, first
assert first.count("vrc.static_device_result_provenance") >= 5, first
assert first.count("vrc.static_device_operand_provenance") >= 8, first
identity_calls = [line for line in first.splitlines() if "call @identity" in line]
assert "occurrence = 0" in identity_calls[0] and "resource_ids = [0 : i32]" in identity_calls[0]
assert "resource_ids = [1 : i32]" not in identity_calls[0]
assert "occurrence = 1" in identity_calls[1] and "resource_ids = [1 : i32]" in identity_calls[1]
assert "resource_ids = [0 : i32]" not in identity_calls[1]
selects = [line for line in first.splitlines() if "arith.select" in line]
assert "resource_ids = [0 : i32, 1 : i32]" in selects[0]
assert "may_be_null = true" in selects[1] and "resource_ids = [0 : i32]" in selects[1]
allocation = next(line for line in first.splitlines() if "call @clCreateBuffer" in line)
assert "resource_ids = [0 : i32]" in allocation and "resource_ids = [1 : i32]" in allocation
assert "resource_ids = [0 : i32, 1 : i32]" not in allocation
unknown_identity = identity_calls[-1]
assert "unknown = true" in unknown_identity
assert first.count("callee = @make, caller = @Run") >= 4, first

loop_source = source.with_name("static_device_resource_provenance_loop.mlir")
loop = subprocess.run(command[:-1] + [loop_source], text=True, capture_output=True)
assert loop.returncode == 0, (loop.stdout, loop.stderr)
release = next(line for line in loop.stdout.splitlines() if "call @clReleaseMemObject" in line)
assert "resource_ids = [0 : i32, 1 : i32]" in release, release

resolve_source = source.with_name("static_device_resource_resolve.mlir")
resolve = subprocess.run(command[:-1] + [resolve_source], text=True, capture_output=True)
assert resolve.returncode == 0, (resolve.stdout, resolve.stderr)
resolve_second = subprocess.run(
    command[:-1] + [resolve_source], text=True, capture_output=True
)
assert resolve_second.returncode == 0, (
    resolve_second.stdout,
    resolve_second.stderr,
)
assert resolve_second.stdout == resolve.stdout
resolve_rerun = subprocess.run(
    command[:-1] + ["--vrc-propagate-device-resource-provenance", resolve_source],
    text=True,
    capture_output=True,
)
assert resolve_rerun.returncode == 0, (
    resolve_rerun.stdout,
    resolve_rerun.stderr,
)
assert resolve_rerun.stdout == resolve.stdout
resolve_call = next(
    line
    for line in resolve.stdout.splitlines()
    if "call @udonclResolvePhysicalBuffer" in line
)
assert "vrc.static_device_operand_provenance" in resolve_call, resolve_call
assert "index = 0 : i32" in resolve_call, resolve_call
assert "resource_ids = [0 : i32]" in resolve_call, resolve_call
assert "index = 1 : i32" not in resolve_call, resolve_call
assert "vrc.static_device_result_provenance" not in resolve_call, resolve_call
dispatch = next(
    line for line in first.splitlines()
    if "call @__vrc_enqueue_probe_device_args" in line
)
assert "vrc.static_device_operand_provenance" in dispatch, dispatch
assert "resource_ids = [0 : i32]" in dispatch, dispatch

# First visits to a long chain are progress. Classifying its shared cell as
# a Device resource at the end also legitimately revisits every earlier read.
block_count = 10_010
chain = "".join(
    f'  ^step{n}:\n    %read{n} = "udonhl.load"(%slot) '
    '<{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>\n'
    f"    cf.br ^step{n + 1}\n"
    for n in range(block_count)
)
large = subprocess.run(
    command[:-1] + ["-"],
    input=f"""\
module {{
  func.func private @clCreateBuffer() -> !udonhl.ptr<0>
  func.func private @clReleaseMemObject(!udonhl.ptr<0>) -> i32
  func.func @Runner() -> i32 attributes {{udoncl.export}} {{
    %zero = arith.constant 0 : i32
    %four = arith.constant 4 : i32
    %slot = "udonhl.alloca"(%four) <{{alignment = 4 : i64}}> : (i32) -> !udonhl.ptr<0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%null, %slot) <{{alignment = 4 : i64}}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %buffer = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    cf.br ^step0
{chain}  ^step{block_count}:
    "udonhl.store"(%buffer, %slot) <{{alignment = 4 : i64}}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %status = func.call @clReleaseMemObject(%buffer) : (!udonhl.ptr<0>) -> i32
    return %status : i32
  }}
}}
""",
    text=True,
    capture_output=True,
    timeout=30,
)
assert large.returncode == 0, large.stderr
release = next(line for line in large.stdout.splitlines() if "call @clReleaseMemObject" in line)
assert "resource_ids = [0 : i32]" in release, release

print("static_device_resource_provenance=passed contexts=2 join=finite")
