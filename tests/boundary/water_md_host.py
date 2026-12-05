"""Build the water MD example (examples/water-md) and run its Host natively.

`build` compiles the example as a Unity library through the source-tree UdonCL
package (udoncl_add_unity_library) to Udon Assembly with its rgba32_float
texel format, and checks the artifact: ready for Unity, the Host exports and
the public state buffer of the generated binding, and the Udon heap budget
of the dispatch sites and their materials. On Linux, whose native renderer
(Lavapipe) has RGBA8 word texels only, it builds a second artifact with
rgba8_unorm texels for `host`.

`host` links examples/water-md/host.c into tests/boundary/water_md_host_runner
.cpp, which implements the OpenCL API the Host calls over the native fragment
renderer with the artifact's kernel shaders, and drives the exports as U#
would. It checks the ice lattice and the forces against the NumPy reference
(tests/boundary/water_md_reference.py), the steps bit for bit against the
kernel-level dynamics of tests/boundary/water_md.py (the same shaders
dispatched by water-md-runner in the Host's order), and the dispatch trace:
explicit A -> B and B -> A sites, every step ending in the public state A.
"""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import water_md as kernel_test  # noqa: E402
import water_md_reference as ref  # noqa: E402

root = Path(__file__).resolve().parents[2]
NATIVE_TEXEL_FORMAT = kernel_test.TEXEL_FORMAT
UNITY_TEXEL_FORMAT = "rgba32_float"
TARGET = "water-md-unity-library"

CL_SUCCESS = 0
CL_BUILD_PROGRAM_FAILURE = -11
CL_INVALID_VALUE = -30
CL_INVALID_OPERATION = -59

# The Host's fixed time step and the defaults of its parameters (host.c).
DT = 10.0
GRAVITY = 1e-6
FRICTION = 0.003
DEFAULT_KELVIN = 200.0
DEFAULT_TEMPERATURE = 2000
REBUILD_INTERVAL = 10
# The pre-melt phase of initialize_from_liquid_fraction: 500 steps (5 ps)
# with the liquid cells at 450 K.
PREMELT_STEPS = 500
PREMELT_TEMPERATURE = 4500


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def run(command, **options):
    return kernel_test.run(command, **options)


# ------------------------------------------------------------------ build


def build_artifact(args, binary, texel_format):
    if binary.exists():
        shutil.rmtree(binary)
    binary.mkdir(parents=True)
    run(
        [
            args.cmake, "-S", root / "examples/water-md", "-B", binary, "-G", args.generator,
            f"-DCMAKE_MAKE_PROGRAM={args.make_program}", f"-DUdonCL_DIR={root / 'cmake'}",
            f"-DUDONCLC_EXECUTABLE={Path(args.compiler).resolve()}",
            f"-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}",
            f"-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}",
            f"-DWATER_MD_TEXEL_FORMAT={texel_format}",
        ],
        timeout=600,
    )
    run([args.cmake, "--build", binary, "--target", TARGET], timeout=1800)
    return binary / "udoncl" / TARGET / "artifact"


# Export -> (asynchronous, parameter names and kinds). An export that
# launches Device work is an asynchronous Start* method of the binding.
EXPORTS = {
    "Initialize": (True, [("seed", "i32")]),
    "Step": (True, [("steps", "i32")]),
    "SetTemperatureGrid": (True, [("grid", "i32_array")]),
    "SetParameters": (False, [("gravity", "f32"), ("friction", "f32")]),
    "MeasureLiquidFraction": (True, []),
    "ReadLiquidFraction": (False, [("fraction", "i32_array")]),
    "InitializeFromLiquidFraction": (True, [("fraction", "i32_array")]),
    "Dispose": (False, []),
}
# Kernel -> its constant NDRange (8192 columns by rows, or one row).
KERNELS = {
    "water_neighbor_count": [8192, 2],
    "water_neighbor_build": [8192, 8],
    "water_neighbor_mutual": [8192, 8],
    "water_force": [8192, 2],
    "water_drift": [8192, 4],
    "water_kick": [8192, 4],
    "water_order": [8192, 2],
    "water_liquid_fraction": [2048, 1],
}
# Kernel -> its dispatch sites, one per static buffer combination: the
# forces of state B in a step and of state A after a (re)start, and the
# mutual list of the steps and of a measurement. Every other kernel has one.
DISPATCH_SITES = {"water_force": 2, "water_neighbor_mutual": 2}
# Udon heap material slots a program may declare.
MATERIAL_SLOT_LIMIT = 512


def check_unity_artifact(artifact):
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"] is True
    program = manifest["program"]
    assert program["name"] == "water_md" and program["texel_format"] == UNITY_TEXEL_FORMAT, program
    assert program["binding_class"] == "UdonclWaterMdBinding", program
    assert (artifact / "host.uasm").is_file()

    exports = {export["public_name"]: export for export in manifest["exports"]}
    assert set(exports) == set(EXPORTS), sorted(exports)
    for name, (asynchronous, parameters) in EXPORTS.items():
        export = exports[name]
        assert export["async"] is asynchronous, (name, export["async"])
        assert [(p["name"], p["kind"]) for p in export["parameters"]] == parameters, (name, export["parameters"])
        assert export["result"]["kind"] == "i32", (name, export["result"])

    # The public buffers the display reads: state A (8 float words per
    # particle) and the order of the last measurement (4 float words per
    # particle, q first), both written and read by the Device and by U#.
    buffers = manifest["device"]["buffers"]
    public = {buffer["name"]: buffer for buffer in buffers if "public_access" in buffer}
    assert sorted(public) == ["order", "particles"], sorted(public)
    for name, words in [("particles", ref.STATE_WORDS), ("order", ref.ORDER_WORDS)]:
        buffer = public[name]
        assert buffer["public_access"] == "inout", buffer
        assert buffer["element_type"] == "float32", buffer
        assert buffer["logical_bytes"] == ref.PARTICLES * words * 4, buffer
        assert buffer["format"] == UNITY_TEXEL_FORMAT, buffer
        assert buffer["source"] == {"kind": "host_variable", "symbol": name}, buffer
    particles = public["particles"]

    kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
    assert set(kernels) == set(KERNELS), sorted(kernels)
    for name, kernel in kernels.items():
        assert kernel["profile"] == "gather-f32", (name, kernel["profile"])
        assert kernel["global_size"][:2] == KERNELS[name], (name, kernel["global_size"])
        assert len(kernel["args"]) <= 16, name
        assert len([arg for arg in kernel["args"] if arg.get("access") == "write"]) == 1, name

    # Every dispatch site has its own material slot in the Udon heap; the
    # Host loops over steps instead of unrolling them, so a kernel has one
    # site per static buffer combination it is launched on.
    sites = manifest["dispatch_sites"]
    materials = manifest["dispatch_materials"]
    for name, kernel in kernels.items():
        expected = DISPATCH_SITES.get(name, 1)
        site_count = sum(1 for site in sites if site["kernel_id"] == kernel["id"])
        material_count = sum(1 for material in materials if material["kernel_id"] == kernel["id"])
        assert site_count == material_count == expected, (name, site_count, material_count, expected)
    assert len(materials) == len(sites) == sum(DISPATCH_SITES.get(name, 1) for name in kernels), (
        len(materials),
        len(sites),
    )
    assert len(materials) <= MATERIAL_SLOT_LIMIT

    binding = (artifact / "binding.cs").read_text(encoding="utf-8")
    for method in [
        "public int StartInitialize(int seed, UdonSharpBehaviour receiver, string completionEvent)",
        "public int StartStep(int steps, UdonSharpBehaviour receiver, string completionEvent)",
        "public int TryDispose(out int result)",
        "public int StartSetTemperatureGrid(int[] grid, UdonSharpBehaviour receiver, string completionEvent)",
        "public int TrySetParameters(float gravity, float friction, out int result)",
        "public int StartMeasureLiquidFraction(UdonSharpBehaviour receiver, string completionEvent)",
        "public int TryReadLiquidFraction(int[] fraction, out int result)",
        "public int StartInitializeFromLiquidFraction(int[] fraction, UdonSharpBehaviour receiver, "
        "string completionEvent)",
        "public int TryWriteParticles(float[] source)",
        "public int StartReadParticles(float[] destination, UdonSharpBehaviour receiver, string completionEvent)",
        "public RenderTexture GetParticlesTexture()",
        "public const int ParticlesTextureWidth = 2048;",
        "public const int ParticlesTextureHeight = 4;",
        "public RenderTexture GetOrderTexture()",
        "public const int OrderTextureWidth = 2048;",
        f"public const int OrderTextureHeight = {public['order']['height']};",
        "public int EnsureDeviceBuffersCreated()",
    ]:
        assert method in binding, method
    # While a step (or any export or readback) is pending, the binding
    # rejects a new temperature grid with StatusBusy before it reaches the
    # Host; U# retries on a later frame.
    body = method_body(binding, "public int StartSetTemperatureGrid(")
    busy = body.index("if (busy || readbackBusy)\n                return StatusBusy;")
    assert busy < body.index("busy = true;") < body.index('SendCustomEvent("__0_SetTemperatureGrid")'), body
    print(
        f"unity_library={TARGET} program=water_md texel_format={UNITY_TEXEL_FORMAT} "
        f"exports={len(exports)} kernels={len(kernels)} dispatch_sites={len(sites)} "
        f"materials={len(materials)}/{MATERIAL_SLOT_LIMIT} raw_heap_words={program['raw_heap_words']} "
        f"public=particles({particles['public_access']})"
    )


def method_body(source, signature):
    """The text of the C# method that starts with `signature`."""
    start = source.index(signature)
    end = source.index("\n        }\n", start)
    return source[start:end]


def build(args):
    output = args.output.resolve()
    unity = build_artifact(args, output / "unity", UNITY_TEXEL_FORMAT)
    check_unity_artifact(unity)
    if NATIVE_TEXEL_FORMAT != UNITY_TEXEL_FORMAT:
        build_artifact(args, output / "native", NATIVE_TEXEL_FORMAT)


def native_artifact(output):
    folder = "unity" if NATIVE_TEXEL_FORMAT == UNITY_TEXEL_FORMAT else "native"
    return output / folder / "udoncl" / TARGET / "artifact"


# ------------------------------------------------------------------- host


class Host:
    """A water-md-host-runner session: the commands queue up and run in one
    process; `execute` returns the status lines of the exports."""

    def __init__(self, device, runner, artifact, work):
        self.runner = runner
        self.device = device
        self.work = work
        manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
        self.declarations = []
        for kernel in sorted(manifest["device"]["kernels"], key=lambda kernel: kernel["name"]):
            fragment = device.shader(artifact / f"kernels/kernel_{kernel['id']}.hlsl", "frag")
            kinds = "".join(
                ("w" if arg["access"] == "write" else "r") if arg["kind"] == "buffer" else "s"
                for arg in kernel["args"]
            )
            reads = [arg for arg in kernel["args"] if arg["kind"] == "buffer" and arg["access"] == "read"]
            rows = max(1, *(-(-arg["required_bytes"] // (4 * 8192)) for arg in reads))
            width, height = kernel["global_size"][:2]
            self.declarations.append(
                f"kernel {kernel['name']} {kernel['id']} {fragment} {width * height} {width} {height} "
                f"{rows} {kernel_test.TEXEL_WORDS} {kinds}"
            )
        self.commands = []
        self.files = 0

    def path(self, name):
        self.files += 1
        return self.work / f"host_{self.files}_{name}"

    def call(self, command):
        """Queue an export call; `execute` returns its status line."""
        self.commands.append(command)

    def save(self, *what, dtype=np.float32):
        path = self.path("_".join(what) + ".bin")
        self.commands.append(f"save {' '.join(what)} {path}")
        return lambda: np.fromfile(path, dtype=dtype)

    def load(self, array):
        path = self.path("load.bin")
        np.ascontiguousarray(array).tofile(path)
        self.commands.append(f"load particles {path}")

    def trace(self):
        path = self.path("trace.txt")
        self.commands.append(f"trace {path}")
        return lambda: read_trace(path)

    def execute(self, timeout=3600):
        script = "\n".join(self.declarations + ["session"] + self.commands) + "\n"
        result = run([self.runner, self.device.vertex], input=script, timeout=timeout)
        self.commands = []
        lines = result.stdout.strip().splitlines()
        assert lines and lines[-1].startswith("ok "), lines[-4:]
        print(f"host_runner: {lines[-1]}")
        calls = []
        for line in lines[:-1]:
            if line.startswith("live "):
                # ("live", objects not yet released, releases of a handle
                # that was not live).
                objects, stale = line.split()[1:]
                calls.append(("live", int(objects.split("=")[1]), int(stale.split("=")[1])))
                continue
            name, status, dispatches = line.split()
            calls.append((name, int(status.split("=")[1]), int(dispatches.split("=")[1])))
        return calls


def read_trace(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    particles = int(lines[0].split()[1])
    launches = []
    for line in lines[1:]:
        kernel, output, inputs, scalars = line.split()
        launches.append(
            (
                kernel,
                int(output),
                [int(value) for value in inputs.split(",")],
                [] if scalars == "-" else [int(value, 16) for value in scalars.split(",")],
            )
        )
    return particles, launches


def expect(calls, expected):
    """Compare (export, status, dispatches) lines; None skips a field."""
    assert len(calls) == len(expected), (calls, expected)
    for actual, wanted in zip(calls, expected):
        for got, want in zip(actual, wanted):
            assert want is None or got == want, (actual, wanted)


def states(words):
    return words.reshape(-1, ref.STATE_WORDS)


# Positions of the Host's float32 lattice against the float64 reference
# rounded to float32 (A): a few float32 ulps at 50 A (3.8e-6 A).
LATTICE_TOLERANCE = 2e-5


def check_lattice(state):
    expected, _ = ref.ice_ih_block()
    expected = expected.astype(np.float32)
    error = np.abs(state[:, 0:3].astype(np.float64) - expected).max()
    assert error < LATTICE_TOLERANCE, error
    assert np.all(state[:, 3:8] == 0.0), "the block starts at rest"
    # The order and the neighbors of every site agree with the reference.
    assert np.array_equal(ref.neighbor_list(state[:, 0:3]), ref.neighbor_list(expected))
    print(f"lattice sites={len(state)} max_error={error:.2e}A bound={LATTICE_TOLERANCE:.0e}A")


def check_initial_forces(state, mutual, force):
    assert np.array_equal(mutual, ref.mutual_list(ref.neighbor_list(state[:, 0:3])))
    expected, energy = ref.forces(state[:, 0:3].astype(np.float64), mutual)
    actual = force.astype(np.float64)
    force_error = np.abs(actual[:, 0:3] - expected).max()
    energy_error = np.abs(actual[:, 3] - energy).max()
    print(
        f"initial_forces max_force_error={force_error:.2e} max_energy_error={energy_error:.2e} "
        f"energy={actual[:, 3].sum():.3f}/{energy.sum():.3f}kcal/mol"
    )
    assert force_error < kernel_test.FORCE_TOLERANCE, force_error
    assert energy_error < kernel_test.ENERGY_TOLERANCE, energy_error


def check_step_launches(particles, launches, first_step, steps, seed, gravity=GRAVITY, friction=FRICTION):
    """The launches of `steps` steps from `first_step`: a rebuild from state A
    before every REBUILD_INTERVAL-th step, then drift A -> B, the forces of
    B and the kick B -> A, each through the same fixed buffers."""
    position = 0
    drifted = forces = neighbors = temperature = None
    for index in range(first_step, first_step + steps):
        if index and index % REBUILD_INTERVAL == 0:
            names = [launch[0] for launch in launches[position:position + 3]]
            assert names == ["water_neighbor_count", "water_neighbor_build", "water_neighbor_mutual"], names
            count, build_list, mutual = launches[position:position + 3]
            assert count[2] == [particles] and build_list[2] == [particles, count[1]], (count, build_list)
            assert mutual[2] == [build_list[1]], mutual
            assert neighbors in (None, mutual[1])
            neighbors = mutual[1]
            position += 3
        drift, force, kick = launches[position:position + 3]
        position += 3
        assert [drift[0], force[0], kick[0]] == ["water_drift", "water_force", "water_kick"]
        # Drift: state A, its forces and the temperature grid -> state B.
        assert drift[2][0] == particles and drift[1] != particles, drift
        assert drift[3] == [f32_bits(DT), f32_bits(gravity)], drift
        drifted = drifted or drift[1]
        forces = forces or drift[2][1]
        temperature = temperature or drift[2][2]
        assert drift[1] == drifted and drift[2] == [particles, forces, temperature], drift
        # Forces of state B.
        assert force[2][0] == drifted and force[1] == forces, force
        assert neighbors in (None, force[2][1])
        neighbors = force[2][1]
        # Kick: state B -> state A, the public buffer.
        assert kick[2] == [drifted, forces, temperature] and kick[1] == particles, kick
        assert kick[3] == [f32_bits(DT), f32_bits(gravity), f32_bits(friction), index, seed], kick
    assert position == len(launches), (position, len(launches))
    return drifted, forces, neighbors


def check_initialize_launches(particles, launches):
    names = [launch[0] for launch in launches]
    assert names == ["water_neighbor_count", "water_neighbor_build", "water_neighbor_mutual", "water_force"], names
    count, build_list, mutual, force = launches
    assert count[2] == [particles] and build_list[2] == [particles, count[1]]
    assert mutual[2] == [build_list[1]]
    # The forces of the initial state read state A.
    assert force[2] == [particles, mutual[1]], force


def simulate(device, state, steps, seed, temperature=DEFAULT_KELVIN):
    """The kernel-level dynamics of water_md.py from `state`."""
    simulation = kernel_test.Simulation(
        device, state.copy(), temperature, gravity=GRAVITY, friction=FRICTION, seed=seed
    )
    simulation.advance(steps)
    return simulation


def check_lifecycle(host, device):
    """initialize builds the lattice and its forces; step advances it bit
    for bit as the kernel-level dynamics; dispose releases every object."""
    host.call("initialize 1")
    initial = host.save("particles")
    mutual = host.save("output", "water_neighbor_mutual", dtype=np.uint32)
    force = host.save("output", "water_force")
    initialize_trace = host.trace()
    host.call("initialize 1")
    host.call("step 3")
    host.call("step 0")
    host.call("step -1")
    host.call("step 9")
    step_trace = host.trace()
    stepped = host.save("particles")
    host.call("dispose")
    host.call("live")
    host.call("step 1")
    host.call("dispose")
    host.call("initialize 2")
    host.call("dispose")
    host.call("live")
    expect(
        host.execute(),
        [
            ("initialize", CL_SUCCESS, 4),
            ("initialize", CL_INVALID_OPERATION, 0),
            ("step", CL_SUCCESS, 9),
            ("step", CL_SUCCESS, 0),
            ("step", CL_INVALID_VALUE, 0),
            ("step", CL_SUCCESS, 30),
            ("dispose", CL_SUCCESS, 0),
            ("live", 0, 0),
            ("step", CL_INVALID_OPERATION, 0),
            ("dispose", CL_INVALID_OPERATION, 0),
            ("initialize", CL_SUCCESS, 4),
            ("dispose", CL_SUCCESS, 0),
            ("live", 0, 0),
        ],
    )
    state = states(initial())
    check_lattice(state)
    check_initial_forces(state, mutual().reshape(-1, ref.NEIGHBORS), force().reshape(-1, ref.FORCE_WORDS))
    particles, launches = initialize_trace()
    check_initialize_launches(particles, launches)
    particles, launches = step_trace()
    check_step_launches(particles, launches, 0, 12, 1)

    simulation = simulate(device, state, 12, 1)
    expected = simulation.sample()
    device.execute()
    expected_state, _ = expected()
    actual = states(stepped())
    assert np.array_equal(actual.view(np.uint32), expected_state.astype(np.float32).view(np.uint32)), (
        np.abs(actual - expected_state).max()
    )
    print(
        f"lifecycle steps=3+0+9 bitexact_state={actual.size}/{actual.size} display=particles(A) "
        f"T={ref.kinetic_temperature(actual):.1f}K"
    )
    return state


def check_failed_initialize(host):
    """An initialize that fails releases what it created, and only that: the
    kernels of an earlier initialize, released by its dispose, are not
    released again (the Host clears every handle it releases). Initialize
    then succeeds again."""
    host.call("initialize 3")
    host.call("dispose")
    host.call("live")
    host.call("fail build")
    host.call("initialize 4")
    host.call("live")
    host.call("step 1")
    host.call("dispose")
    host.call("initialize 5")
    host.call("step 1")
    host.call("dispose")
    host.call("live")
    expect(
        host.execute(),
        [
            ("initialize", CL_SUCCESS, 4),
            ("dispose", CL_SUCCESS, 0),
            ("live", 0, 0),
            ("initialize", CL_BUILD_PROGRAM_FAILURE, 0),
            ("live", 0, 0),
            ("step", CL_INVALID_OPERATION, 0),
            ("dispose", CL_INVALID_OPERATION, 0),
            ("initialize", CL_SUCCESS, 4),
            ("step", CL_SUCCESS, 3),
            ("dispose", CL_SUCCESS, 0),
            ("live", 0, 0),
        ],
    )
    print("failed_initialize status=CL_BUILD_PROGRAM_FAILURE live=0 stale_releases=0")


def int_file(host, values):
    path = host.path("ints.bin")
    np.asarray(values, dtype=np.int32).tofile(path)
    return path


def check_temperature(host, device):
    """set_temperature_grid uploads the targets the kick reads and
    set_parameters its gravity and friction; an invalid argument changes
    nothing."""
    cells = np.arange(ref.CELLS)
    # 450 K for ix < 4, 250 K beyond, with a per-cell offset that exposes the
    # cell order (0.1 K units).
    grid = np.where(cells % ref.GRID < 4, 4500, 2500) + (cells % 7) * 10
    gravity, friction = 2e-7, 0.02
    host.call(f"grid {int_file(host, grid)}")
    host.call(f"parameters {f32_bits(gravity):08x} {f32_bits(friction):08x}")
    host.call("initialize 5")
    initial = host.save("particles")
    invalid_grids = [grid[:-1], np.append(grid, 2500), [], np.where(cells == 9, -1, grid),
                     np.where(cells == 500, 10001, grid)]
    for values in invalid_grids:
        host.call(f"grid {int_file(host, values)}")
    for values in [(gravity, -0.01), (float("nan"), friction), (gravity, float("inf")), (float("-inf"), friction)]:
        host.call(f"parameters {f32_bits(values[0]):08x} {f32_bits(values[1]):08x}")
    host.call("step 1")
    default = host.save("input", "water_kick", "2", dtype=np.uint32)
    host.call(f"grid {int_file(host, grid)}")
    host.call("step 14")
    targets = host.save("input", "water_kick", "2", dtype=np.uint32)
    host.trace()
    host.call(f"parameters {f32_bits(gravity):08x} {f32_bits(friction):08x}")
    host.call("step 5")
    trace = host.trace()
    final = host.save("particles")
    host.call("dispose")
    expect(
        host.execute(),
        [("grid", CL_INVALID_OPERATION, 0), ("parameters", CL_INVALID_OPERATION, 0), ("initialize", CL_SUCCESS, 4)]
        + [("grid", CL_INVALID_VALUE, 0)] * len(invalid_grids)
        + [("parameters", CL_INVALID_VALUE, 0)] * 4
        + [
            ("step", CL_SUCCESS, 3),
            ("grid", CL_SUCCESS, 0),
            ("step", CL_SUCCESS, 45),
            ("parameters", CL_SUCCESS, 0),
            ("step", CL_SUCCESS, 15),
            ("dispose", CL_SUCCESS, 0),
        ],
    )
    assert np.all(default() == DEFAULT_TEMPERATURE), "200 K by default; the invalid grids changed nothing"
    assert np.array_equal(targets(), grid), "the kick reads the grid U# set"
    particles, launches = trace()
    check_step_launches(particles, launches, 15, 5, 5, gravity, friction)

    simulation = kernel_test.Simulation(
        device, states(initial()).copy(), DEFAULT_KELVIN, gravity=GRAVITY, friction=FRICTION, seed=5
    )
    simulation.advance(1)
    simulation.set_temperature(grid / 10.0)
    simulation.advance(14)
    simulation.gravity, simulation.friction = gravity, friction
    simulation.advance(5)
    expected = simulation.sample()
    device.execute()
    actual = states(final())
    assert np.array_equal(actual.view(np.uint32), expected()[0].astype(np.float32).view(np.uint32))
    print(
        f"temperature grid={ref.CELLS} cells invalid_grids={len(invalid_grids)} invalid_parameters=4 "
        f"bitexact_state={actual.size}/{actual.size} steps=1+14+5"
    )


def check_measured_fraction(state, mutual, order, fraction):
    """The measurement of a state: the mutual list of a fresh rebuild, the
    order of the reference, and the per-mille liquid fraction of every
    cell from those orders, exactly."""
    assert np.array_equal(mutual, ref.mutual_list(ref.neighbor_list(state[:, 0:3])))
    q = order[:, 0]
    expected, neighbors = ref.tetrahedral_order(state[:, 0:3], mutual)
    error = np.abs(q.astype(np.float64) - expected).max()
    assert error < kernel_test.ORDER_TOLERANCE, error
    assert np.array_equal(order[:, 1], neighbors)
    per_mille, population, _ = ref.liquid_fraction(state[:, 0:3], q)
    assert np.array_equal(fraction, per_mille.astype(np.int32)), np.argwhere(fraction != per_mille)[:5]
    return error, population


def check_liquid_fraction(host, device):
    """measure_liquid_fraction builds its own neighbor list of state A and
    runs the order and fraction kernels; read_liquid_fraction then copies
    the 512 per-mille values. On a known state they equal the reference; on
    the running dynamics the measurement leaves the steps' list alone, so
    the steps stay bit for bit equal to the kernel-level dynamics without
    it."""
    # The known state of water_md.py: a noisy ice block whose left half
    # is disordered.
    known = kernel_test.ice_state(16)
    rng = np.random.default_rng(17)
    hot = known[:, 0] < 0.5 * ref.BOX[0]
    known[hot, 0:3] += rng.normal(scale=0.35, size=(int(hot.sum()), 3)).astype(np.float32)
    known[:, 0:3] = np.clip(known[:, 0:3], 0.01, ref.BOX - 0.01)
    unmeasured = host.path("unmeasured.bin")
    host.call(f"fraction {ref.CELLS} {unmeasured}")
    host.call("initialize 7")
    host.call(f"fraction {ref.CELLS} {unmeasured}")
    host.load(known)
    start_trace = host.trace()
    host.call("measure")
    measure_trace = host.trace()
    known_mutual = host.save("output", "water_neighbor_mutual", dtype=np.uint32)
    known_order = host.save("output", "water_order")
    known_fraction = host.path("known_fraction.bin")
    host.call(f"fraction {ref.CELLS} {known_fraction}")
    host.call(f"fraction {ref.CELLS - 1} {host.path('short.bin')}")
    host.call(f"fraction {ref.CELLS + 1} {host.path('long.bin')}")
    host.call("dispose")
    # The dynamics with a measurement after 4 steps.
    host.call("initialize 7")
    initial = host.save("particles")
    host.call("step 4")
    host.call("measure")
    measured = host.save("particles")
    running_mutual = host.save("output", "water_neighbor_mutual", dtype=np.uint32)
    running_order = host.save("output", "water_order")
    running_fraction = host.path("running_fraction.bin")
    host.call(f"fraction {ref.CELLS} {running_fraction}")
    host.call("step 8")
    final = host.save("particles")
    host.call("dispose")
    expect(
        host.execute(),
        [
            ("fraction", CL_INVALID_OPERATION, 0),
            ("initialize", CL_SUCCESS, 4),
            ("fraction", CL_INVALID_OPERATION, 0),
            ("measure", CL_SUCCESS, 5),
            ("fraction", CL_SUCCESS, 0),
            ("fraction", CL_INVALID_VALUE, 0),
            ("fraction", CL_INVALID_VALUE, 0),
            ("dispose", CL_SUCCESS, 0),
            ("initialize", CL_SUCCESS, 4),
            ("step", CL_SUCCESS, 12),
            ("measure", CL_SUCCESS, 5),
            ("fraction", CL_SUCCESS, 0),
            ("step", CL_SUCCESS, 27),
            ("dispose", CL_SUCCESS, 0),
        ],
    )
    particles, launches = measure_trace()
    names = [launch[0] for launch in launches]
    assert names == [
        "water_neighbor_count", "water_neighbor_build", "water_neighbor_mutual", "water_order",
        "water_liquid_fraction",
    ], names
    count, _, mutual, order, fraction = launches
    assert count[2] == [particles] and order[2] == [particles, mutual[1]], (count, order)
    assert fraction[2] == [particles, order[1]], fraction
    # The measurement's list is not the list of the steps.
    _, start = start_trace()
    step_list = [launch[1] for launch in start if launch[0] == "water_neighbor_mutual"]
    assert len(step_list) == 1 and mutual[1] != step_list[0], (mutual, step_list)

    values = np.fromfile(known_fraction, dtype=np.int32)
    error, population = check_measured_fraction(
        known, known_mutual().reshape(-1, ref.NEIGHBORS), known_order().reshape(-1, ref.ORDER_WORDS), values
    )
    cell_x = np.arange(ref.CELLS) % ref.GRID
    occupied = population > 0
    hot_mean = values[occupied & (cell_x < 4)].mean()
    cold_mean = values[occupied & (cell_x >= 4)].mean()
    assert hot_mean > cold_mean, (hot_mean, cold_mean)
    running_error, _ = check_measured_fraction(
        states(measured()), running_mutual().reshape(-1, ref.NEIGHBORS),
        running_order().reshape(-1, ref.ORDER_WORDS), np.fromfile(running_fraction, dtype=np.int32),
    )

    simulation = kernel_test.Simulation(
        device, states(initial()).copy(), DEFAULT_KELVIN, gravity=GRAVITY, friction=FRICTION, seed=7
    )
    simulation.advance(12)
    expected = simulation.sample()
    device.execute()
    actual = states(final())
    assert np.array_equal(actual.view(np.uint32), expected()[0].astype(np.float32).view(np.uint32))
    print(
        f"liquid_fraction known_state exact={ref.CELLS}/{ref.CELLS} max_order_error={error:.2e} "
        f"mean_hot={hot_mean:.0f} mean_cold={cold_mean:.0f} running max_order_error={running_error:.2e} "
        f"bitexact_state={actual.size}/{actual.size} steps=4+measure+8"
    )


def rebuilds(first_step, steps):
    return sum(1 for index in range(first_step, first_step + steps) if index and index % REBUILD_INTERVAL == 0)


def check_premelt(host, device):
    """initialize_from_liquid_fraction, for a late joiner: the ice block at
    rest, then PREMELT_STEPS steps with the cells whose fraction exceeds 500
    at 450 K and the others at the grid U# set, which it then restores. With
    the cells ix < 4 marked liquid, those melt by liquid fraction while the
    others stay ice."""
    del device
    cells = np.arange(ref.CELLS)
    cell_x = cells % ref.GRID
    marked = np.where(cell_x < 4, 1000, 0)
    # 250.0 to 250.2 K: physically the default, but a grid U# set.
    grid = 2500 + cells % 3
    host.call(f"premelt {int_file(host, marked)}")
    host.call("initialize 9")
    for values in [marked[:-1], np.append(marked, 0), [], np.where(cells == 3, -1, marked),
                   np.where(cells == 300, 1001, marked)]:
        host.call(f"premelt {int_file(host, values)}")
    host.call(f"grid {int_file(host, grid)}")
    host.call("step 2")
    host.call("measure")
    host.trace()
    host.call(f"premelt {int_file(host, marked)}")
    premelt_trace = host.trace()
    stale = host.path("stale.bin")
    host.call(f"fraction {ref.CELLS} {stale}")
    host.call("step 1")
    restored = host.save("input", "water_kick", "2", dtype=np.uint32)
    after_trace = host.trace()
    host.call("measure")
    order = host.save("output", "water_order")
    state = host.save("particles")
    melted = host.path("melted.bin")
    host.call(f"fraction {ref.CELLS} {melted}")
    host.call("dispose")
    phase = 4 + 3 * PREMELT_STEPS + 3 * rebuilds(0, PREMELT_STEPS)
    expect(
        host.execute(),
        [("premelt", CL_INVALID_OPERATION, 0), ("initialize", CL_SUCCESS, 4)]
        + [("premelt", CL_INVALID_VALUE, 0)] * 5
        + [
            ("grid", CL_SUCCESS, 0),
            ("step", CL_SUCCESS, 6),
            ("measure", CL_SUCCESS, 5),
            ("premelt", CL_SUCCESS, phase),
            ("fraction", CL_INVALID_OPERATION, 0),
            ("step", CL_SUCCESS, 3 + 3 * rebuilds(PREMELT_STEPS, 1)),
            ("measure", CL_SUCCESS, 5),
            ("fraction", CL_SUCCESS, 0),
            ("dispose", CL_SUCCESS, 0),
        ],
    )
    # The phase restarts from the block: its first launches are those of
    # initialize, then PREMELT_STEPS steps from step 0; the next step goes
    # on from there, with the grid U# set restored.
    particles, launches = premelt_trace()
    check_initialize_launches(particles, launches[:4])
    check_step_launches(particles, launches[4:], 0, PREMELT_STEPS, 9)
    particles, launches = after_trace()
    check_step_launches(particles, launches, PREMELT_STEPS, 1, 9)
    assert np.array_equal(restored(), grid), "the grid U# set is restored after the phase"

    final = states(state())
    fraction = np.fromfile(melted, dtype=np.int32)
    q = order().reshape(-1, ref.ORDER_WORDS)[:, 0]
    per_mille, population, liquid = ref.liquid_fraction(final[:, 0:3], q)
    assert np.array_equal(fraction, per_mille.astype(np.int32))
    occupied = population >= 10
    hot = occupied & (cell_x < 4)
    cold = occupied & (cell_x >= 5)
    hot_liquid = liquid[hot].sum() / population[hot].sum()
    cold_liquid = liquid[cold].sum() / population[cold].sum()
    cold_q = q[final[:, 0] >= 5 * ref.BOX[0] / ref.GRID].mean()
    print(
        f"premelt steps={PREMELT_STEPS} kelvin={PREMELT_TEMPERATURE / 10:g} hot_cells={int(hot.sum())} "
        f"liquid_hot={hot_liquid:.3f} median_hot_cell={np.median(fraction[hot]):.0f} "
        f"hot_cells_above_300={(fraction[hot] > 300).mean():.2f} liquid_cold={cold_liquid:.3f} q_cold={cold_q:.3f}"
    )
    # The marked cells melt ...
    assert hot_liquid > 0.5 and np.median(fraction[hot]) > 500, (hot_liquid, np.median(fraction[hot]))
    assert (fraction[hot] > 300).mean() > 0.95
    # ... while the cells one cell beyond them stay ice.
    assert cold_liquid < 0.2 and cold_q > 0.85, (cold_liquid, cold_q)


# The long runs of check_ice_holds: 15000 steps (150 ps) each, about 75 s
# of the sample at 2 steps per frame and 100 frames per second.
ICE_HOLD_STEPS = 15000
ICE_HOLD_BLOCK = 2500


def ice_state(host, steps, grid=None):
    """Queues initialize, an optional grid and `steps` steps in blocks with a
    measurement after each; returns the per-block (state, order) loaders."""
    host.call("initialize 1")
    if grid is not None:
        host.call(f"grid {int_file(host, grid)}")
    blocks = []
    for _ in range(steps // ICE_HOLD_BLOCK):
        host.call(f"step {ICE_HOLD_BLOCK}")
        host.call("measure")
        blocks.append((host.save("particles"), host.save("output", "water_order")))
    host.call("dispose")
    return blocks


def liquid_share(state, order, mask_of_cells=None):
    """The liquid molecules of the occupied cells (at least 10 molecules),
    or of the given cells among them, over their molecules."""
    per_mille, population, liquid = ref.liquid_fraction(state[:, 0:3], order[:, 0])
    cells = population >= 10
    if mask_of_cells is not None:
        cells &= mask_of_cells
    return liquid[cells].sum() / population[cells].sum()


def check_ice_holds(host):
    """The default target holds the ice block for a long run, and a heated
    corner melts without melting the far cells.

    mW ice Ih melts at 274.6 K in bulk, but this block is about 5 nm across:
    a third of its molecules are surface molecules, whose order falls below
    0.8 when the surface premelts, and its melting point is lower. The
    default gravity of 1e-6 A/fs^2 presses on the block (about 4600 bar at
    its floor) and lowers it further: at 230 K the liquid share of a resting
    block reaches 0.11 to 0.16 in 150 ps, while at the default 200 K it
    grows from 0.06 to 0.08. With a corner of 2 x 2 x 2 cells at 450 K, the
    corner melts to about 0.6 and cells with at least two intervening cold
    columns stay at about 0.10 at 200 K."""
    cells = np.arange(ref.CELLS)
    ix, iy, iz = cells % ref.GRID, (cells // ref.GRID) % ref.GRID, cells // (ref.GRID * ref.GRID)
    hot = (ix >= 2) & (ix <= 3) & (iz >= 1) & (iz <= 2) & (iy <= 1)
    far = (ix >= ix[hot].max() + 3) | (iz >= iz[hot].max() + 3)
    resting = ice_state(host, ICE_HOLD_STEPS)
    heated = ice_state(host, ICE_HOLD_STEPS, np.where(hot, 4500, DEFAULT_TEMPERATURE))
    calls = host.execute(timeout=7200)
    assert all(status == CL_SUCCESS for _, status, _ in calls), calls
    rest = [liquid_share(states(s()), o().reshape(-1, ref.ORDER_WORDS)) for s, o in resting]
    corner = [
        (liquid_share(states(s()), q, hot), liquid_share(states(s()), q, far))
        for s, o in heated
        for q in [o().reshape(-1, ref.ORDER_WORDS)]
    ]
    print(
        "ice_holds steps={} resting_liquid={} corner_hot_far={}".format(
            ICE_HOLD_STEPS,
            " ".join(f"{value:.3f}" for value in rest),
            " ".join(f"{a:.3f}/{b:.3f}" for a, b in corner),
        )
    )
    # The resting block stays ice: its surface film does not grow.
    assert max(rest) < 0.10, rest
    assert rest[-1] - rest[0] < 0.03, rest
    # The heated corner melts, the far cells stay ice.
    assert min(hot for hot, _ in corner[1:]) > 0.45, corner
    assert max(far for _, far in corner) < 0.12, corner



# The runs of check_liquid_slumps: the whole block pre-melted for 500 steps
# (5 ps) at 450 K, then 2000 steps (20 ps) at 300 K, measured every 500.
SLUMP_PREMELT_STEPS = 500
SLUMP_STEPS = 2000
SLUMP_BLOCK = 500
# The floor: 4 x 4 A bins of the x-z plane that hold a condensed molecule
# below 5 A.
FLOOR_HEIGHT = 5.0
FLOOR_BIN = 4.0


def condensed(order):
    """The molecules with at least one order neighbor; the others are
    vapor."""
    return order[:, 1] >= 1


def floor_footprint(state, order):
    """Occupied area (A^2) and robust X/Z widths (A) of the condensed floor layer."""
    floor = condensed(order) & (state[:, 1] < FLOOR_HEIGHT)
    horizontal = state[floor][:, [0, 2]]
    bins = np.floor((horizontal - 0.5 * ref.BOX[[0, 2]]) / FLOOR_BIN).astype(int)
    widths = np.ptp(np.percentile(horizontal, [2, 98], axis=0), axis=0)
    return np.unique(bins, axis=0).shape[0] * FLOOR_BIN**2, widths


def check_liquid_slumps(host):
    """Exercise the desktop preset: 5 ps at 450 K and then a 300 K hold.

    The cold block is compact. The melted block loses height while its
    condensed floor layer widens in X and Z.
    """
    def sample():
        host.call("measure")
        return host.save("particles"), host.save("output", "water_order")

    host.call("initialize 1")
    ice = sample()
    host.call(f"grid {int_file(host, np.full(ref.CELLS, 4500))}")
    host.call(f"step {SLUMP_PREMELT_STEPS}")
    melted = sample()
    host.call(f"grid {int_file(host, np.full(ref.CELLS, 3000))}")
    blocks = []
    for _ in range(SLUMP_STEPS // SLUMP_BLOCK):
        host.call(f"step {SLUMP_BLOCK}")
        blocks.append(sample())
    host.call("dispose")
    calls = host.execute()
    assert all(status == CL_SUCCESS for _, status, _ in calls), calls

    def load(saved):
        state, order = saved
        return states(state()).astype(np.float64), order().reshape(-1, ref.ORDER_WORDS)

    ice, melted, blocks = load(ice), load(melted), [load(block) for block in blocks]
    for state, _ in [ice, melted] + blocks:
        assert state.shape == (ref.PARTICLES, ref.STATE_WORDS)
        assert np.all(np.isfinite(state))
        assert np.all((state[:, :3] >= 0.0) & (state[:, :3] <= ref.BOX))

    def heights(state, order):
        y = state[condensed(order), 1]
        return np.percentile(y, 98), y.mean()

    (top, mean), (final_top, final_mean) = heights(*melted), heights(*blocks[-1])
    top_drop, mean_drop = top - final_top, mean - final_mean
    ice_area, ice_width = floor_footprint(*ice)
    early_area, early_width = floor_footprint(*blocks[0])
    final_area, final_width = floor_footprint(*blocks[-1])
    # The mean temperature of the samples of the last 1000 steps.
    tail = blocks[-(1000 // SLUMP_BLOCK):]
    kelvin = np.mean([ref.kinetic_temperature(state) for state, _ in tail])
    vapor = max(int((~condensed(order)).sum()) for _, order in [melted] + blocks)
    print(
        f"liquid_slumps steps={SLUMP_PREMELT_STEPS}+{SLUMP_STEPS} top={top:.2f}->{final_top:.2f} "
        f"top_drop={top_drop:.2f} mean_drop={mean_drop:.2f} "
        f"floor_area={ice_area:.0f}->{early_area:.0f}->{final_area:.0f} "
        f"floor_xz={ice_width.round(2)}->{early_width.round(2)}->{final_width.round(2)} "
        f"kelvin={kelvin:.1f} vapor={vapor}"
    )
    # The liquid sinks and spreads ...
    assert top_drop >= 5.5 and mean_drop >= 5.0, (top_drop, mean_drop)
    assert early_area >= 1.35 * ice_area and final_area >= 1.75 * ice_area, (ice_area, early_area, final_area)
    assert np.all(final_width - ice_width >= 10.0), (ice_width, final_width)
    # ... at the bath's 300 K, without boiling off.
    assert abs(kelvin - 300.0) <= 15.0, kelvin
    assert vapor < 20, vapor

CHECKS = ["lifecycle", "failed_initialize", "temperature", "liquid_fraction", "premelt"]
# Long runs, CTest tests of their own (water-md-ice-holds,
# water-md-liquid-slumps).
LONG_CHECKS = ["ice_holds", "liquid_slumps"]


def host_checks(args):
    output = args.output.resolve()
    artifact = native_artifact(output)
    # A run of selected checks (water-md-ice-holds) works apart from the
    # default checks (water-md-host), so the two can run in parallel.
    work = output / ("host-work-" + "-".join(args.check) if args.check else "host-work")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    device = kernel_test.Device(work, Path(args.kernel_runner).resolve(), artifact)
    host = Host(device, Path(args.runner).resolve(), artifact, work)
    selected = args.check or CHECKS
    if "lifecycle" in selected:
        check_lifecycle(host, device)
    if "failed_initialize" in selected:
        check_failed_initialize(host)
    if "temperature" in selected:
        check_temperature(host, device)
    if "liquid_fraction" in selected:
        check_liquid_fraction(host, device)
    if "premelt" in selected:
        check_premelt(host, device)
    if "ice_holds" in selected:
        check_ice_holds(host)
    if "liquid_slumps" in selected:
        check_liquid_slumps(host)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    for option in ["cmake", "generator", "make-program", "compiler", "clang", "llvm-link"]:
        build_parser.add_argument(f"--{option}", required=True)
    build_parser.add_argument("--output", required=True, type=Path)
    host_parser = commands.add_parser("host")
    host_parser.add_argument("--runner", required=True)
    host_parser.add_argument("--kernel-runner", required=True)
    host_parser.add_argument("--output", required=True, type=Path)
    host_parser.add_argument("--check", action="append", choices=CHECKS + LONG_CHECKS)
    args = parser.parse_args()
    if args.command == "build":
        build(args)
    else:
        host_checks(args)


if __name__ == "__main__":
    main()
