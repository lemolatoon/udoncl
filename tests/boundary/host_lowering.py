"""Build a minimal Host C of tests/build/host_lowering and run it natively.

Each case is one Host lowering bug. The Host compiles as a Unity library
through the source-tree UdonCL package (udoncl_add_unity_library) to Udon
Assembly, which must be ready for Unity, and its artifact is checked. The
same Host C, linked natively into tests/boundary/host_lowering_runner.cpp,
then runs over an OpenCL API that draws the artifact's kernel shaders on the
native fragment renderer, and its results are checked.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
environment = dict(os.environ)
if sys.platform != "win32":
    icds = list(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    assert icds, "install mesa-vulkan-drivers and libvulkan-dev"
    environment["VK_DRIVER_FILES"] = environment["VK_ICD_FILENAMES"] = str(icds[0])

CL_SUCCESS = 0
CL_INVALID_OPERATION = -59
WORDS = 32


def run(command, **options):
    result = subprocess.run(
        [str(value) for value in command], text=True, capture_output=True, env=environment, **options
    )
    assert result.returncode == 0, (command, result.stdout[-4000:], result.stderr[-4000:])
    return result


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def build(args, case):
    binary = args.output / "build"
    if binary.exists():
        shutil.rmtree(binary)
    binary.mkdir(parents=True)
    run(
        [
            args.cmake, "-S", root / "tests/build/host_lowering", "-B", binary, "-G", args.generator,
            f"-DCMAKE_MAKE_PROGRAM={args.make_program}", f"-DUdonCL_DIR={root / 'cmake'}",
            f"-DUDONCLC_EXECUTABLE={Path(args.compiler).resolve()}",
            f"-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}",
            f"-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}",
        ],
        timeout=600,
    )
    target = "host-lowering-" + case.replace("_", "-")
    run([args.cmake, "--build", binary, "--target", target], timeout=1800)
    artifact = binary / "udoncl" / target / "artifact"
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"] is True
    assert (artifact / "host.uasm").is_file()
    exports = {export["public_name"] for export in manifest["exports"]}
    assert exports == {"Initialize", "Run", "ReadResult", "Dispose"}, sorted(exports)
    return artifact, manifest


class Host:
    """A host-lowering runner session over the artifact's kernels: the
    commands queue up and run in one process."""

    def __init__(self, args, artifact, manifest):
        self.runner = args.runner
        self.work = args.output / "work"
        self.work.mkdir(exist_ok=True)
        self.vertex = self.shader(self.work / "fullscreen.hlsl", "vert", write=True)
        self.commands = []
        kernels = manifest.get("device", {}).get("kernels", [])
        for kernel in sorted(kernels, key=lambda kernel: kernel["name"]):
            fragment = self.shader(artifact / f"kernels/kernel_{kernel['id']}.hlsl", "frag")
            kinds = "".join(
                ("w" if arg["access"] == "write" else "r") if arg["kind"] == "buffer" else "s"
                for arg in kernel["args"]
            )
            words = kernel["global_size"][0] * kernel["global_size"][1]
            self.commands.append(f"kernel {kernel['name']} {kernel['id']} {fragment} {words} {kinds}")
        if kernels:
            self.commands.append("session")

    def shader(self, path, stage, write=False):
        if write:
            path.write_text(
                "float4 vert(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3.0 : -1.0, "
                "id == 1 ? 3.0 : -1.0, 0, 1); }\n",
                encoding="utf-8",
            )
        if sys.platform == "win32":
            return path
        glslang = shutil.which("glslangValidator")
        assert glslang, "install glslang-tools"
        binary = self.work / (path.stem + f".{stage}.spv")
        run([glslang, "-D", "-V", "-S", stage, "-e", stage, "--auto-map-locations", path, "-o", binary])
        return binary

    def execute(self, commands):
        script = "\n".join(self.commands + commands) + "\n"
        result = run([self.runner, self.vertex], input=script, timeout=600)
        lines = result.stdout.strip().splitlines()
        assert lines and lines[-1].startswith("ok "), lines[-4:]
        print("\n".join(lines))
        return lines[:-1]


def status(line):
    """(export, status, dispatches) of an export line."""
    name, result, dispatches = line.split()
    return name, int(result.split("=")[1]), int(dispatches.split("=")[1])


def material_input_entries(uasm):
    """The buffer pool entries the Udon Host binds as `_input_0` of each
    dispatch material: every `SetTexture` of the material's first input takes
    the texture that the closest preceding buffer pool `Get` read."""
    lines = [line.strip() for line in uasm.read_text(encoding="utf-8").splitlines()]
    constants = {}
    for line in lines:
        name, _, rest = line.partition(": %SystemInt32, ")
        if rest and name.startswith("__vrc_constant_"):
            constants[name] = int(rest)
    entries = {}
    for index, line in enumerate(lines):
        if not (
            line.startswith("PUSH, __udoncl_dispatch_material_")
            and lines[index + 1] == "PUSH, __udoncl_material_input_0"
            and "SetTexture" in lines[index + 3]
        ):
            continue
        texture = lines[index + 2]
        get = max(
            at for at in range(index) if lines[at] == texture and lines[at - 2] == "PUSH, __udoncl_buffer_pool"
        )
        material = line.split(", ")[1]
        entries.setdefault(material, []).append(constants[lines[get - 1].split(", ")[1]])
    return entries


def words(line):
    assert line.startswith("result "), line
    return [int(word, 16) for word in line.split()[1].split(",")]


# ------------------------------------------------------------------ cases


def check_two_buffers(args, case="two_buffers"):
    """One kernel launched from two sites on two different static buffers."""
    artifact, manifest = build(args, case)
    kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
    assert set(kernels) == {"host_lowering_scale"}, sorted(kernels)
    kernel = kernels["host_lowering_scale"]
    # Each launch site is its own dispatch with its own material, which binds
    # the buffers of that site.
    sites = manifest["dispatch_sites"]
    materials = manifest["dispatch_materials"]
    assert len(sites) == 2 and len(materials) == 2, (sites, materials)
    assert {material["kernel_id"] for material in materials} == {kernel["id"]}, materials
    # The Udon Host binds the input texture of each material from the buffer
    # pool entry of its own site: `first` (entry 0) and `second` (entry 1),
    # the buffers in creation order.
    inputs = material_input_entries(artifact / "host.uasm")
    assert inputs == {material["slot"]: [entry] for material, entry in zip(materials, [0, 1])}, inputs

    host = Host(args, artifact, manifest)
    factor = 3
    lines = host.execute(["initialize", f"run {factor}", "result 64", "trace", "dispose", "live"])
    assert status(lines[0]) == ("initialize", CL_SUCCESS, 0), lines[0]
    assert status(lines[1]) == ("run", CL_SUCCESS, 2), lines[1]
    expected = [f32_bits(float(factor * index + 1)) for index in range(WORDS)]
    expected += [f32_bits(float(factor * (100 + index) + 1)) for index in range(WORDS)]
    assert words(lines[2]) == expected, lines[2]
    # Buffer ids in creation order: first 1, second 2, output 3.
    assert lines[3] == "trace host_lowering_scale:1->3,host_lowering_scale:2->3", lines[3]
    assert status(lines[4]) == ("dispose", CL_SUCCESS, 0), lines[4]
    assert lines[5] == "live objects=0", lines[5]
    print(f"{case} dispatch_sites={len(sites)} materials={len(materials)} results=64/64")


def check_constant_table(args, case="constant_table"):
    """A constant float table read at a constant byte offset plus an index."""
    artifact, manifest = build(args, case)
    assert not manifest.get("device", {}).get("kernels"), manifest.get("device")
    sites = [0.0, 1.5, 2.5, 3.5, 10.0, 11.5, 12.5, 13.5]
    columns = [0, 1, 2, 3, 6, -1]
    commands = ["initialize"]
    for column in columns:
        commands += [f"run {column}", "result 2"]
    host = Host(args, artifact, manifest)
    lines = host.execute(commands + ["dispose"])
    assert status(lines[0]) == ("initialize", CL_SUCCESS, 0), lines[0]
    for index, column in enumerate(columns):
        assert status(lines[1 + 2 * index]) == ("run", CL_SUCCESS, 0), lines[1 + 2 * index]
        expected = [f32_bits(sites[column & 3]), f32_bits(sites[4 + (column & 3)])]
        assert words(lines[2 + 2 * index]) == expected, (column, lines[2 + 2 * index])
    assert status(lines[-1]) == ("dispose", CL_SUCCESS, 0), lines[-1]
    print(f"{case} columns={len(columns)}")


def check_equality_latch(args):
    """Loops whose latch compares the index with `!=`."""
    artifact, manifest = build(args, "equality_latch")
    assert not manifest.get("device", {}).get("kernels"), manifest.get("device")
    seeds = [0, 1, -3, 1000]
    commands = ["initialize"]
    for seed in seeds:
        commands += [f"run {seed}", "result 2"]
    host = Host(args, artifact, manifest)
    lines = host.execute(commands + ["dispose"])
    assert status(lines[0]) == ("initialize", CL_SUCCESS, 0), lines[0]
    for index, seed in enumerate(seeds):
        assert status(lines[1 + 2 * index]) == ("run", CL_SUCCESS, 0), lines[1 + 2 * index]
        expected = [f32_bits(float(16 * seed + 120)), f32_bits(float(seed + 15))]
        assert words(lines[2 + 2 * index]) == expected, (seed, lines[2 + 2 * index])
    assert status(lines[-1]) == ("dispose", CL_SUCCESS, 0), lines[-1]
    print(f"equality_latch seeds={len(seeds)}")


def check_two_rows(args):
    """A two-iteration loop over the rows of a constant table, whose latch
    continues while the row equals its start."""
    artifact, manifest = build(args, "two_rows")
    assert not manifest.get("device", {}).get("kernels"), manifest.get("device")
    table = [[0.5, 1.5, 2.5, 3.5], [10.5, 11.5, 12.5, 13.5]]
    columns = [0, 1, 2, 3, 6, -1]
    commands = ["initialize"]
    for column in columns:
        commands += [f"run {column}", "result 2"]
    host = Host(args, artifact, manifest)
    lines = host.execute(commands + ["dispose"])
    assert status(lines[0]) == ("initialize", CL_SUCCESS, 0), lines[0]
    for index, column in enumerate(columns):
        assert status(lines[1 + 2 * index]) == ("run", CL_SUCCESS, 0), lines[1 + 2 * index]
        expected = [f32_bits(table[row][column & 3] * float(column)) for row in range(2)]
        assert words(lines[2 + 2 * index]) == expected, (column, lines[2 + 2 * index])
    assert status(lines[-1]) == ("dispose", CL_SUCCESS, 0), lines[-1]
    print(f"two_rows columns={len(columns)}")


def check_clear_kernel(args):
    """A kernel handle that dispose releases and clears to 0."""
    artifact, manifest = build(args, "clear_kernel")
    kernels = {kernel["name"] for kernel in manifest["device"]["kernels"]}
    assert kernels == {"host_lowering_scale"}, sorted(kernels)
    assert len(manifest["dispatch_sites"]) == 1, manifest["dispatch_sites"]
    host = Host(args, artifact, manifest)
    lines = host.execute(
        [
            "initialize", "run 3", f"result {WORDS}", "dispose", "live",
            # Disposed: the cleared handle tells the exports the kernel is gone.
            "run 3", "dispose",
            # initialize creates the kernel again.
            "initialize", "run 5", f"result {WORDS}", "dispose", "live",
        ]
    )
    assert status(lines[0]) == ("initialize", CL_SUCCESS, 0), lines[0]
    assert status(lines[1]) == ("run", CL_SUCCESS, 1), lines[1]
    assert words(lines[2]) == [f32_bits(float(3 * index + 1)) for index in range(WORDS)], lines[2]
    assert status(lines[3]) == ("dispose", CL_SUCCESS, 0), lines[3]
    assert lines[4] == "live objects=0", lines[4]
    assert status(lines[5]) == ("run", CL_INVALID_OPERATION, 0), lines[5]
    assert status(lines[6]) == ("dispose", CL_INVALID_OPERATION, 0), lines[6]
    assert status(lines[7]) == ("initialize", CL_SUCCESS, 0), lines[7]
    assert status(lines[8]) == ("run", CL_SUCCESS, 1), lines[8]
    assert words(lines[9]) == [f32_bits(float(5 * index + 1)) for index in range(WORDS)], lines[9]
    assert status(lines[10]) == ("dispose", CL_SUCCESS, 0), lines[10]
    assert lines[11] == "live objects=0", lines[11]
    print("clear_kernel cycles=2")


def global_bytes(module):
    """The initial bytes of every udonhl.global of a module (MLIR text) that
    has a byte array initial value, by symbol name."""
    found = {}
    for line in module.splitlines():
        if '"udonhl.global"' not in line:
            continue
        name = re.search(r'sym_name = "([^"]+)"', line)
        value = re.search(r"initial_value = array<i8: ([-0-9, ]+)>", line)
        if name and value:
            found[name.group(1)] = bytes(int(byte) & 0xFF for byte in value.group(1).split(","))
    return found


def kernel_name_table(module):
    """{kernel name: id} that the OpenCL runtime's generated
    udoncl_user_kernel_id returns in a linked Host module (MLIR text). For
    every `udoncl_string_equal(name, literal)`, the literal is the bytes of
    the global whose address the function takes, and the id is the value
    the branch or the select on the comparison takes when it is not 0."""
    lines = module.splitlines()
    start = [index for index, line in enumerate(lines) if "func.func private @udoncl_user_kernel_id(" in line]
    assert len(start) == 1, "the linked Host has no udoncl_user_kernel_id"
    body = []
    for line in lines[start[0] + 1 :]:
        if line.startswith("  }"):
            break
        body.append(line.strip())
    text = "\n".join(body)
    constants = dict(re.findall(r"(%\S+) = arith\.constant (-?\d+) : i32", text))
    addresses = {
        value: quoted or plain
        for value, quoted, plain in re.findall(r'(%\S+) = udonhl\.address_of @(?:"([^"]+)"|([\w$.]+))', text)
    }
    literals = global_bytes(module)
    table = {}
    for result, address in re.findall(r"(%\S+) = call @udoncl_string_equal\(%\S+, (%\S+)\)", text):
        compared = re.search(rf"(%\S+) = arith\.cmpi eq, {re.escape(result)}, %\S+ : i32", text)
        assert compared, (result, text)
        different = re.escape(compared.group(1))
        taken = re.search(rf"cf\.cond_br {different}, \^\w+, \^\w+\((%\S+) : i32\)", text) or re.search(
            rf"arith\.select {different}, %\S+, (%\S+) : i32", text
        )
        assert taken, (compared.group(1), text)
        name = literals[addresses[address]]
        assert name.endswith(b"\0"), name
        table[name[:-1].decode()] = int(constants[taken.group(1)])
    return table


def check_kernel_names(args):
    """Three kernels created by name, where the OpenCL runtime's string
    literals share their symbol names with the Host's."""
    artifact, manifest = build(args, "kernel_names")
    kernels = {kernel["name"]: kernel["id"] for kernel in manifest["device"]["kernels"]}
    names = ["host_lowering_name_a", "host_lowering_name_b", "host_lowering_name_c"]
    assert kernels == {name: 1024 + index for index, name in enumerate(names)}, kernels
    # Linking the OpenCL runtime into the Host keeps both sets of literals,
    # and the runtime's kernel name table compares with its own, so every
    # kernel name finds its own id. Natively the Host links no runtime: only
    # the linked Host can show this.
    module = (artifact / "frontend.recovered.mlir").read_text(encoding="utf-8")
    literals = list(global_bytes(module).values())
    for name in names:
        copies = literals.count(name.encode() + b"\0")
        assert copies == 2, (name, copies)
    table = kernel_name_table(module)
    assert table == kernels, table

    host = Host(args, artifact, manifest)
    lines = host.execute(["initialize", "run 0", f"result {WORDS}", "trace", "dispose"])
    assert status(lines[0]) == ("initialize", CL_SUCCESS, 0), lines[0]
    assert status(lines[1]) == ("run", CL_SUCCESS, 3), lines[1]
    assert words(lines[2]) == [f32_bits(float(2 * index + 5)) for index in range(WORDS)], lines[2]
    # Buffer ids in creation order: input 1, middle 2, output 3.
    assert lines[3] == (
        "trace host_lowering_name_a:1->2,host_lowering_name_b:2->3,host_lowering_name_c:3->2"
    ), lines[3]
    assert status(lines[4]) == ("dispose", CL_SUCCESS, 0), lines[4]
    print(f"kernel_names kernels={len(table)}")


CASES = {
    "two_buffers": check_two_buffers,
    "constant_table": check_constant_table,
    # The same sites as a two-dimensional table.
    "constant_rows": lambda args: check_constant_table(args, "constant_rows"),
    "equality_latch": check_equality_latch,
    "clear_kernel": check_clear_kernel,
    # The two launches of two_buffers through a Host helper that takes the
    # input buffer as a cl_mem parameter.
    "buffer_helper": lambda args: check_two_buffers(args, "buffer_helper"),
    "two_rows": check_two_rows,
    "kernel_names": check_kernel_names,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--cmake", required=True)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--make-program", required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--clang", required=True)
    parser.add_argument("--llvm-link", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    CASES[args.case](args)


if __name__ == "__main__":
    main()
