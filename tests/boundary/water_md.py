"""Execute the water MD Device kernels natively and check them against the
NumPy reference (tests/boundary/water_md_reference.py).

`build` compiles the kernels of examples/water-md as a Unity library through
the source-tree UdonCL package (udoncl_add_unity_library, tests/infrastructure/water_md)
with the rgba32_float texel format on Windows and rgba8_unorm elsewhere, so
every kernel goes through the gather proof and the HLSL emitter. `kernels`
runs each kernel's artifact shader on the native fragment renderer (D3D11
WARP or Lavapipe) through tests/boundary/water_md_runner.cpp and compares
its output with the reference. `dynamics` runs the Host's dispatch sequence
(drift A -> B, forces, kick B -> A, a neighbor rebuild every 10 steps) on
the 4096-molecule ice block: NVE energy conservation, the Langevin bath
reaching its target, and the melting of heated cells. WATER_MD_TEXEL_FORMAT
overrides the texel format.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import water_md_reference as ref  # noqa: E402

root = Path(__file__).resolve().parents[2]
environment = dict(os.environ)
if sys.platform != "win32":
    icds = list(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    assert icds, "install mesa-vulkan-drivers and libvulkan-dev"
    environment["VK_DRIVER_FILES"] = environment["VK_ICD_FILENAMES"] = str(icds[0])
TEXEL_FORMAT = os.environ.get("WATER_MD_TEXEL_FORMAT") or (
    "rgba32_float" if sys.platform == "win32" else "rgba8_unorm"
)
TEXEL_WORDS = 4 if TEXEL_FORMAT == "rgba32_float" else 1


def run(command, **options):
    result = subprocess.run(
        [str(value) for value in command], text=True, capture_output=True, env=environment, **options
    )
    assert result.returncode == 0, (command, result.stdout[-4000:], result.stderr[-4000:])
    return result


def build(args):
    output = args.output.resolve()
    binary = output / "build"
    if binary.exists():
        shutil.rmtree(binary)
    binary.mkdir(parents=True)
    run(
        [
            args.cmake, "-S", root / "tests/infrastructure/water_md", "-B", binary, "-G", args.generator,
            f"-DCMAKE_MAKE_PROGRAM={args.make_program}", f"-DUdonCL_DIR={root / 'cmake'}",
            f"-DUDONCLC_EXECUTABLE={Path(args.compiler).resolve()}",
            f"-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}",
            f"-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}",
            f"-DWATER_MD_TEXEL_FORMAT={TEXEL_FORMAT}",
        ],
        timeout=600,
    )
    run([args.cmake, "--build", binary, "--target", "water-md-kernels"], timeout=1800)
    artifact = binary / "udoncl/water-md-kernels/artifact"
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"] is True
    assert manifest["program"].get("texel_format", "rgba8_unorm") == TEXEL_FORMAT, manifest["program"]
    kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
    for name, kernel in sorted(kernels.items()):
        assert kernel["profile"] == "gather-f32", (name, kernel["profile"])
        assert kernel["local_size"] == [1, 1, 1], name
        writes = [arg for arg in kernel["args"] if arg.get("access") == "write"]
        assert len(writes) == 1, name
        print(f"kernel={name} id={kernel['id']} global={kernel['global_size'][:2]}")
    print(f"unity_library=water-md-kernels texel_format={TEXEL_FORMAT} kernels={len(kernels)}")


class Device:
    """The runner session over the artifact's kernels; commands queue up and
    run in one runner process. `artifact` defaults to the water-md-kernels
    library `build` writes under `output`."""

    def __init__(self, output, runner, artifact=None):
        self.output = output.resolve()
        self.runner = runner
        artifact = Path(artifact) if artifact else self.output / "build/udoncl/water-md-kernels/artifact"
        manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
        self.kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
        self.work = self.output / "work"
        self.work.mkdir(exist_ok=True)
        vertex = self.work / "fullscreen.hlsl"
        vertex.write_text(
            "float4 vert(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3.0 : -1.0, "
            "id == 1 ? 3.0 : -1.0, 0, 1); }\n",
            encoding="utf-8",
        )
        self.vertex = self.shader(vertex, "vert")
        self.declarations = []
        for name, kernel in sorted(self.kernels.items()):
            fragment = self.shader(artifact / f"kernels/kernel_{kernel['id']}.hlsl", "frag")
            buffers = [arg for arg in kernel["args"] if arg["kind"] == "buffer"]
            inputs = [arg for arg in buffers if arg["access"] == "read"]
            scalars = [arg for arg in kernel["args"] if arg["kind"] != "buffer"]
            words = kernel["global_size"][0] * kernel["global_size"][1]
            rows = max(1, *(-(-arg["required_bytes"] // (4 * 8192)) for arg in inputs))
            self.declarations.append(
                f"kernel {name} {kernel['id']} {fragment} {words} {len(inputs)} {len(scalars)} {rows} {TEXEL_WORDS}"
            )
        self.commands = []
        self.files = 0

    def shader(self, path, stage):
        if sys.platform == "win32":
            return path
        glslang = shutil.which("glslangValidator")
        assert glslang, "install glslang-tools"
        binary = self.work / (path.stem + f".{stage}.spv")
        run([glslang, "-D", "-V", "-S", stage, "-e", stage, "--auto-map-locations", path, "-o", binary])
        return binary

    def load(self, name, array):
        path = self.work / f"in_{self.files}_{name}.bin"
        self.files += 1
        np.ascontiguousarray(array).astype(array.dtype).tofile(path)
        assert np.asarray(array).dtype.itemsize == 4
        self.commands.append(f"load {name} {path}")

    def dispatch(self, kernel, output, inputs, scalars=()):
        words = []
        for value in scalars:
            if isinstance(value, float):
                words.append(struct.unpack("<I", struct.pack("<f", value))[0])
            else:
                words.append(int(value) & 0xFFFFFFFF)
        text = ",".join(f"{word:08x}" for word in words) if words else "-"
        self.commands.append(f"run {kernel} {output} {','.join(inputs)} {text}")

    def save(self, name):
        """Queue a readback; returns a callable that loads it after `execute`."""
        path = self.work / f"out_{self.files}_{name}.bin"
        self.files += 1
        self.commands.append(f"save {name} {path}")
        return lambda dtype: np.fromfile(path, dtype=dtype)

    def execute(self, timeout=3600):
        script = "\n".join(self.declarations + ["session"] + self.commands) + "\n"
        result = run([self.runner, self.vertex], input=script, timeout=timeout)
        self.commands = []
        print(f"runner: {result.stdout.strip()}")
        return result.stdout.strip()


# ----------------------------------------------------------------- inputs


def ice_state(seed, noise=0.15, scale=1.0):
    """The ice Ih block with Gaussian position noise; `scale` < 1 compresses
    it toward the floor centre so neighbor lists overflow."""
    positions, _ = ref.ice_ih_block()
    centre = np.array([0.5 * ref.BOX[0], 0.0, 0.5 * ref.BOX[2]])
    positions = centre + (positions - centre) * scale
    rng = np.random.default_rng(seed)
    positions = positions + rng.normal(scale=noise, size=positions.shape)
    positions = np.clip(positions, 0.01, ref.BOX - 0.01)
    velocities = ref.maxwell_velocities(len(positions), 250.0, seed + 1)
    return ref.pack_state(positions, velocities)


# ----------------------------------------------------------------- checks


def check_neighbor_count(device):
    cases = {"ice": ice_state(1), "dense": ice_state(2, noise=0.25, scale=0.88)}
    readbacks = {}
    for name, state in cases.items():
        device.load("state", state.view(np.float32))
        device.dispatch("water_neighbor_count", "counts", ["state"])
        readbacks[name] = device.save("counts")
    device.execute()
    for name, state in cases.items():
        actual = readbacks[name](np.uint32).reshape(-1, 4)
        expected = ref.neighbor_counts(state[:, 0:3])
        mismatches = int((actual != expected).any(axis=1).sum())
        overflow = ref.neighbor_overflow(actual)
        assert mismatches == 0, (name, mismatches, np.argwhere(actual != expected)[:5])
        assert overflow == ref.neighbor_overflow(expected)
        if name == "dense":
            assert overflow > 1000, overflow
        print(
            f"neighbor_count[{name}] exact={len(actual) - mismatches}/{len(actual)} "
            f"overflow={overflow} max_candidates={int(actual.sum(axis=1).max())}"
        )


def check_neighbor_build(device):
    cases = {"ice": ice_state(3), "dense": ice_state(4, noise=0.25, scale=0.88)}
    readbacks = {}
    for name, state in cases.items():
        device.load("state", state.view(np.float32))
        device.dispatch("water_neighbor_count", "counts", ["state"])
        device.dispatch("water_neighbor_build", "list", ["state", "counts"])
        readbacks[name] = device.save("list")
    device.execute()
    for name, state in cases.items():
        actual = readbacks[name](np.uint32).reshape(-1, ref.NEIGHBORS)
        expected = ref.neighbor_list(state[:, 0:3])
        mismatches = int((actual != expected).any(axis=1).sum())
        assert mismatches == 0, (name, mismatches, np.argwhere(actual != expected)[:5])
        filled = int((actual != ref.NO_NEIGHBOR).sum())
        print(f"neighbor_build[{name}] exact={len(actual) - mismatches}/{len(actual)} entries={filled}")


def rebuild(device, state="state", mutual="mutual"):
    """Queue the three dispatches of a neighbor-list rebuild."""
    device.dispatch("water_neighbor_count", "counts", [state])
    device.dispatch("water_neighbor_build", "list", [state, "counts"])
    device.dispatch("water_neighbor_mutual", mutual, ["list"])


def symmetric(mutual):
    count = len(mutual)
    pairs = {(i, int(j)) for i in range(count) for j in mutual[i] if j < count}
    return all((j, i) in pairs for i, j in pairs)


def check_neighbor_mutual(device):
    cases = {"ice": ice_state(5), "dense": ice_state(6, noise=0.25, scale=0.88)}
    readbacks = {}
    for name, state in cases.items():
        device.load("state", state.view(np.float32))
        rebuild(device)
        readbacks[name] = device.save("mutual")
    device.execute()
    for name, state in cases.items():
        actual = readbacks[name](np.uint32).reshape(-1, ref.NEIGHBORS)
        neighbors = ref.neighbor_list(state[:, 0:3])
        expected = ref.mutual_list(neighbors)
        mismatches = int((actual != expected).any(axis=1).sum())
        assert mismatches == 0, (name, mismatches, np.argwhere(actual != expected)[:5])
        assert symmetric(actual), name
        dropped = int((neighbors != ref.NO_NEIGHBOR).sum() - (actual != ref.NO_NEIGHBOR).sum())
        if name == "dense":
            assert dropped > 0
        print(f"neighbor_mutual[{name}] exact={len(actual) - mismatches}/{len(actual)} symmetric dropped={dropped}")


# Float32 Device forces against the float64 reference: kcal/mol/A and kcal/mol.
FORCE_TOLERANCE = 2e-3
ENERGY_TOLERANCE = 2e-4


def cutoff_state():
    """Ice plus an isolated pair whose float32 r^2 is the float just below
    the squared cutoff; its float32 square root rounds up to a sigma itself."""
    state = ice_state(18)
    state[0, 0:3] = [20.0, 80.0, 20.0]
    state[1, 0:3] = [20.813142776489258, 79.1456298828125, 24.141834259033203]
    d = state[1, 0:3] - state[0, 0:3]
    cutoff = np.float32(ref.A) * np.float32(ref.SIGMA)
    r2 = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]
    assert r2 < cutoff * cutoff and np.sqrt(r2) == cutoff
    return state


def check_force(device):
    cases = {
        "ice": ice_state(7),
        "disordered": ice_state(8, noise=0.3),
        "dense": ice_state(9, noise=0.25, scale=0.88),
        "cutoff": cutoff_state(),
    }
    readbacks = {}
    for name, state in cases.items():
        device.load("state", state.view(np.float32))
        rebuild(device)
        device.dispatch("water_force", "force", ["state", "mutual"])
        readbacks[name] = (device.save("mutual"), device.save("force"))
    device.execute()
    for name, state in cases.items():
        mutual = readbacks[name][0](np.uint32).reshape(-1, ref.NEIGHBORS)
        actual = readbacks[name][1](np.float32).reshape(-1, ref.FORCE_WORDS).astype(np.float64)
        assert np.array_equal(mutual, ref.mutual_list(ref.neighbor_list(state[:, 0:3])))
        force, energy = ref.forces(state[:, 0:3].astype(np.float64), mutual)
        assert np.all(np.isfinite(actual)), (name, np.argwhere(~np.isfinite(actual))[:4])
        force_error = np.abs(actual[:, 0:3] - force).max()
        energy_error = np.abs(actual[:, 3] - energy).max()
        net = np.abs(actual[:, 0:3].sum(axis=0)).max()
        print(
            f"force[{name}] max_force_error={force_error:.2e} max_energy_error={energy_error:.2e} "
            f"max_force={np.abs(force).max():.2f} energy={actual[:, 3].sum():.3f}/{energy.sum():.3f} "
            f"net_force={net:.2e}"
        )
        assert force_error < FORCE_TOLERANCE, (name, force_error)
        assert energy_error < ENERGY_TOLERANCE, (name, energy_error)
        assert abs(actual[:, 3].sum() - energy.sum()) < ENERGY_TOLERANCE * len(state)
        assert net < FORCE_TOLERANCE * 10


# Integrator tolerances: positions (A; float32 spacing is 7.6e-6 A at 112 A)
# and velocities (A/fs, typically 5e-3).
POSITION_TOLERANCE = 3e-5
VELOCITY_TOLERANCE = 1e-7
DT = 10.0


def integrator_inputs(seed):
    """A hot state with particles crossing every wall, and random forces."""
    rng = np.random.default_rng(seed)
    state = ice_state(seed)
    state[:, 4:7] = ref.maxwell_velocities(len(state), 600.0, seed + 2)
    for axis in range(3):
        low = slice(64 * axis, 64 * axis + 32)
        high = slice(64 * axis + 32, 64 * axis + 64)
        state[low, axis] = rng.uniform(0.0, 0.05, size=32)
        state[low, 4 + axis] = -rng.uniform(0.01, 0.02, size=32)
        state[high, axis] = ref.BOX[axis] - rng.uniform(0.0, 0.05, size=32)
        state[high, 4 + axis] = rng.uniform(0.01, 0.02, size=32)
    force = np.zeros((len(state), ref.FORCE_WORDS), dtype=np.float32)
    force[:, 0:3] = rng.normal(scale=30.0, size=(len(state), 3))
    force[:, 3] = rng.normal(size=len(state))
    return state, force


def compare_state(name, actual, expected):
    position_error = np.abs(actual[:, 0:3] - expected[:, 0:3]).max()
    velocity_error = np.abs(actual[:, 4:7] - expected[:, 4:7]).max()
    assert np.all(actual[:, [3, 7]] == 0.0), name
    assert position_error < POSITION_TOLERANCE, (name, position_error)
    assert velocity_error < VELOCITY_TOLERANCE, (name, velocity_error)
    return position_error, velocity_error


def check_drift(device):
    state, force = integrator_inputs(10)
    gravity = 1e-4
    grid = temperature_grid(np.resize([200.0, 275.0, 300.0, 450.0], ref.CELLS))
    device.load("state_a", state.view(np.float32))
    device.load("force", force)
    device.load("temperature", grid)
    device.dispatch("water_drift", "state_b", ["state_a", "force", "temperature"], [DT, gravity])
    readback = device.save("state_b")
    device.execute()
    actual = readback(np.float32).reshape(-1, ref.STATE_WORDS).astype(np.float64)
    expected = ref.drift(state, force, grid, DT, gravity)
    position_error, velocity_error = compare_state("drift", actual, expected)
    assert np.all(actual[:, 0:3] >= 0.0) and np.all(actual[:, 0:3] <= ref.BOX)
    unbounded = state[:, 0:3] + DT * (
        state[:, 4:7] + 0.5 * DT * ref.acceleration(state[:, 0:3], force, gravity, grid)
    )
    reflected = int(((unbounded < 0.0) | (unbounded > ref.BOX)).sum())
    assert reflected >= 150, reflected
    print(f"drift max_position_error={position_error:.2e} max_velocity_error={velocity_error:.2e} reflected={reflected}")


def temperature_grid(kelvin):
    """A temperature grid buffer (0.1 K units) from per-cell kelvin."""
    return np.round(np.broadcast_to(np.asarray(kelvin, dtype=np.float64), (ref.CELLS,)) * 10.0).astype(np.uint32)


def check_kick(device):
    state, force = integrator_inputs(11)
    state = ref.drift(state, force, temperature_grid(200.0), DT, 0.0).astype(np.float32)
    rng = np.random.default_rng(12)
    grid = temperature_grid(rng.uniform(0.0, 600.0, size=ref.CELLS))
    cases = {
        "langevin": (grid, 1e-4, 0.01, 37, 12345),
        "nve": (grid, 0.0, 0.0, 38, 12345),
    }
    device.load("state_b", state.view(np.float32))
    device.load("force", force)
    readbacks = {}
    for name, (temperature, gravity, friction, step, seed) in cases.items():
        device.load("temperature", temperature)
        device.dispatch(
            "water_kick", "state_a", ["state_b", "force", "temperature"], [DT, gravity, friction, step, seed]
        )
        readbacks[name] = device.save("state_a")
    # Statistics of the Langevin step alone: at rest without forces and with
    # a strong friction, each velocity component is drawn from N(0, kT/m) of
    # its cell's temperature. Half the cells are at 450 K, half at 150 K.
    rest = state.copy()
    rest[:, 4:7] = 0.0
    hot = (np.arange(ref.CELLS) % 2).astype(bool)
    grid = temperature_grid(np.where(hot, 450.0, 150.0))
    device.load("rest", rest)
    device.load("zero_force", np.zeros_like(force))
    device.load("split", grid)
    device.dispatch("water_kick", "thermal", ["rest", "zero_force", "split"], [DT, 0.0, 2.0, 5, 99])
    thermal = device.save("thermal")
    device.execute()
    for name, (temperature, gravity, friction, step, seed) in cases.items():
        actual = readbacks[name](np.float32).reshape(-1, ref.STATE_WORDS).astype(np.float64)
        expected = ref.kick(state, force, temperature, DT, gravity, friction, step, seed)
        position_error, velocity_error = compare_state(name, actual, expected)
        assert np.array_equal(actual[:, 0:3], state[:, 0:3]), "the kick keeps positions"
        print(f"kick[{name}] max_position_error={position_error:.2e} max_velocity_error={velocity_error:.2e}")
    actual = thermal(np.float32).reshape(-1, ref.STATE_WORDS).astype(np.float64)
    in_hot = hot[ref.cells(rest[:, 0:3])]
    for label, members, kelvin in [("450K", in_hot, 450.0), ("150K", ~in_hot, 150.0)]:
        v = actual[members, 4:7].ravel()
        variance = ref.KB * kelvin * ref.KCAL / ref.MASS
        ratio = np.mean(v * v) / variance
        # The variance estimator of n samples has relative spread sqrt(2/n).
        spread = np.sqrt(2.0 / len(v))
        assert abs(ratio - 1.0) < 5.0 * spread, (label, ratio, spread)
        assert abs(v.mean()) < 5.0 * np.sqrt(variance / len(v)), (label, v.mean())
        print(f"langevin[{label}] samples={len(v)} variance_ratio={ratio:.4f} bound={5.0 * spread:.4f}")


ORDER_TOLERANCE = 1e-5


def check_order(device):
    cases = {
        "ice": ice_state(13),
        "disordered": ice_state(14, noise=0.3),
        "sparse": ice_state(15, noise=0.15, scale=1.12),
    }
    readbacks = {}
    for name, state in cases.items():
        device.load("state", state.view(np.float32))
        rebuild(device)
        device.dispatch("water_order", "order", ["state", "mutual"])
        readbacks[name] = (device.save("mutual"), device.save("order"))
    device.execute()
    for name, state in cases.items():
        mutual = readbacks[name][0](np.uint32).reshape(-1, ref.NEIGHBORS)
        words = readbacks[name][1](np.float32).reshape(-1, ref.ORDER_WORDS).astype(np.float64)
        actual = words[:, 0]
        expected, neighbors = ref.tetrahedral_order(state[:, 0:3], mutual)
        assert np.array_equal(words[:, 1], neighbors) and np.all(words[:, 2:] == 0.0), name
        error = np.abs(actual - expected).max()
        zero = int((expected == 0.0).sum())
        print(
            f"order[{name}] max_error={error:.2e} mean_q={actual.mean():.3f} "
            f"liquid_like={(actual < ref.LIQUID_ORDER).mean():.3f} q_zero={zero}"
        )
        assert error < ORDER_TOLERANCE, (name, error)
        if name == "ice":
            assert actual.mean() > 0.9
        if name == "sparse":
            assert 0 < zero < len(state)


def check_liquid_fraction(device):
    # A noisy block with a hot, disordered half (x < half the box width).
    state = ice_state(16)
    rng = np.random.default_rng(17)
    hot = state[:, 0] < 0.5 * ref.BOX[0]
    state[hot, 0:3] += rng.normal(scale=0.35, size=(int(hot.sum()), 3)).astype(np.float32)
    state[:, 0:3] = np.clip(state[:, 0:3], 0.01, ref.BOX - 0.01)
    device.load("state", state.view(np.float32))
    rebuild(device)
    device.dispatch("water_order", "order", ["state", "mutual"])
    device.dispatch("water_liquid_fraction", "fraction", ["state", "order"])
    order = device.save("order")
    readback = device.save("fraction")
    device.execute()
    q = order(np.float32).reshape(-1, ref.ORDER_WORDS)[:, 0]
    words = readback(np.uint32).reshape(-1, ref.FRACTION_WORDS)
    fraction, population, liquid = ref.liquid_fraction(state[:, 0:3], q)
    assert np.array_equal(words[:, 0], fraction), np.argwhere(words[:, 0] != fraction)[:5]
    assert np.array_equal(words[:, 1], population) and np.array_equal(words[:, 2], liquid)
    assert np.all(words[:, 3] == 0) and population.sum() == ref.PARTICLES
    occupied = population > 0
    cell_x = np.arange(ref.CELLS) % ref.GRID
    hot_cells = occupied & (cell_x < 4)
    cold_cells = occupied & (cell_x >= 4)
    print(
        f"liquid_fraction exact={ref.CELLS}/{ref.CELLS} occupied={int(occupied.sum())} "
        f"mean_hot={fraction[hot_cells].mean():.0f} mean_cold={fraction[cold_cells].mean():.0f}"
    )
    assert fraction[hot_cells].mean() > fraction[cold_cells].mean()


CHECKS = {
    "neighbor_count": check_neighbor_count,
    "neighbor_build": check_neighbor_build,
    "neighbor_mutual": check_neighbor_mutual,
    "force": check_force,
    "drift": check_drift,
    "kick": check_kick,
    "order": check_order,
    "liquid_fraction": check_liquid_fraction,
}


# ---------------------------------------------------------------- dynamics

REBUILD_INTERVAL = 10


class Simulation:
    """Queues the Host's dispatch sequence on a Device: per step a drift
    (state A -> B), the forces of B and a kick (B -> A); every
    REBUILD_INTERVAL steps first a neighbor-list rebuild from state A."""

    def __init__(self, device, state, temperature, gravity=0.0, friction=0.0, seed=1, dt=DT):
        self.device = device
        self.gravity = gravity
        self.dt = dt
        self.friction = friction
        self.seed = seed
        self.step = 0
        device.load("state_a", state.view(np.float32))
        self.set_temperature(temperature)
        rebuild(device, "state_a")
        device.dispatch("water_force", "force", ["state_a", "mutual"])

    def set_temperature(self, kelvin):
        self.device.load("temperature", temperature_grid(kelvin))

    def advance(self, steps):
        device = self.device
        for _ in range(steps):
            if self.step and self.step % REBUILD_INTERVAL == 0:
                rebuild(device, "state_a")
            device.dispatch("water_drift", "state_b", ["state_a", "force", "temperature"], [self.dt, self.gravity])
            device.dispatch("water_force", "force", ["state_b", "mutual"])
            device.dispatch(
                "water_kick", "state_a", ["state_b", "force", "temperature"],
                [self.dt, self.gravity, self.friction, self.step, self.seed],
            )
            self.step += 1

    def sample(self):
        """Queue readbacks of state A and its forces; call after execute."""
        state = self.device.save("state_a")
        force = self.device.save("force")
        return lambda: (
            state(np.float32).reshape(-1, ref.STATE_WORDS).astype(np.float64),
            force(np.float32).reshape(-1, ref.FORCE_WORDS).astype(np.float64),
        )

    def order(self):
        """Queue the order and liquid-fraction dispatches on state A (with a
        fresh list) and their readbacks."""
        rebuild(self.device, "state_a", "order_list")
        self.device.dispatch("water_order", "order", ["state_a", "order_list"])
        self.device.dispatch("water_liquid_fraction", "fraction", ["state_a", "order"])
        order = self.device.save("order")
        fraction = self.device.save("fraction")
        return lambda: (
            order(np.float32).reshape(-1, ref.ORDER_WORDS)[:, 0].astype(np.float64),
            fraction(np.uint32).reshape(-1, ref.FRACTION_WORDS),
        )


def total_energy(state, force):
    return ref.kinetic_energy(state) + force[:, 3].sum()


# NVE: the energy per molecule may wander by at most this much (kcal/mol;
# kT at the 160 K the block settles to is 0.32) over 400 steps of 10 fs.
NVE_DRIFT_BOUND = 0.02
# Langevin: the mean kinetic temperature of the second half of each run must
# lie within this fraction of the target.
TEMPERATURE_TOLERANCE = 0.02


def ice_block_state(temperature, seed):
    positions, _ = ref.ice_ih_block()
    velocities = ref.maxwell_velocities(len(positions), temperature, seed) if temperature else np.zeros_like(positions)
    return ref.pack_state(positions, velocities)


def check_nve(device):
    """Velocity Verlet without thermostat or gravity conserves the energy;
    halving dt shrinks the error about four-fold (a second-order integrator
    of forces that are the gradient of the energy)."""
    state = ice_block_state(250.0, 3)
    runs = {}
    for dt, steps in [(DT, 400), (0.5 * DT, 800)]:
        simulation = Simulation(device, state, 250.0, dt=dt)
        every = int(round(100.0 / dt))
        samples = [simulation.sample()]
        for _ in range(steps // every):
            simulation.advance(every)
            samples.append(simulation.sample())
        runs[dt] = samples
    device.execute()
    deviations = {}
    for dt, samples in runs.items():
        values = [sample() for sample in samples]
        energy = np.array([total_energy(*value) for value in values]) / ref.PARTICLES
        assert np.all(np.isfinite(energy)), dt
        deviations[dt] = np.abs(energy - energy[0]).max()
        temperature = ref.kinetic_temperature(values[-1][0])
        print(
            f"nve[dt={dt:g}fs] steps={len(samples) * int(round(100.0 / dt)) - int(round(100.0 / dt))} "
            f"E0={energy[0]:.4f} max_drift={deviations[dt]:.4f} final_drift={energy[-1] - energy[0]:+.4f} "
            f"kcal/mol/molecule T_final={temperature:.1f}K"
        )
    assert deviations[DT] < NVE_DRIFT_BOUND, deviations
    assert deviations[DT] > 3.0 * deviations[0.5 * DT], deviations


def check_langevin(device):
    """From rest, the bath drives a uniform grid to 250 K, then to 150 K."""
    simulation = Simulation(device, ice_block_state(0.0, 0), 250.0, friction=0.01, seed=7)
    phases = []
    for kelvin in [250.0, 150.0]:
        simulation.set_temperature(kelvin)
        samples = []
        for _ in range(60):
            simulation.advance(10)
            samples.append(simulation.sample())
        phases.append((kelvin, samples))
    device.execute()
    for kelvin, samples in phases:
        temperatures = np.array([ref.kinetic_temperature(sample()[0]) for sample in samples])
        settled = temperatures[30:].mean()
        print(
            f"langevin[{kelvin:g}K] friction=0.01/fs steps=600 T(1ps)={temperatures[9]:.1f} "
            f"mean_T(3-6ps)={settled:.1f} spread={temperatures[30:].std():.1f}"
        )
        assert abs(settled - kelvin) < TEMPERATURE_TOLERANCE * kelvin, (kelvin, settled)


def melting_readings(device, heated):
    """Queue an ice block run: 1000 steps at 250 K, then 2000 steps with the
    cells in the left half at 450 K (`heated`) or still at 250 K."""
    cell_x = np.arange(ref.CELLS) % ref.GRID
    simulation = Simulation(device, ice_block_state(250.0, 5), 250.0, friction=0.01, seed=11)
    readings = [(0, simulation.order(), simulation.sample())]
    simulation.advance(1000)
    readings.append((1000, simulation.order(), simulation.sample()))
    if heated:
        simulation.set_temperature(np.where(cell_x < 4, 450.0, 250.0))
    simulation.advance(2000)
    readings.append((3000, simulation.order(), simulation.sample()))
    return readings


def check_melting(device):
    """A 250 K grid keeps ice Ih (order stays high); heating the cells of
    x < half the box width (ix < 4) to 450 K melts them by liquid fraction, while the
    250 K cells stay as ice as in the unheated run (surface premelting of
    the free block faces is the same in both)."""
    cell_x = np.arange(ref.CELLS) % ref.GRID
    runs = {"250K": melting_readings(device, False), "heated": melting_readings(device, True)}
    device.execute()
    summary = {}
    for run_name, readings in runs.items():
        for step, order, sample in readings:
            q, words = order()
            state, _ = sample()
            fraction, population, liquid = words[:, 0], words[:, 1], words[:, 2]
            expected = ref.liquid_fraction(state[:, 0:3].astype(np.float32), q.astype(np.float32))
            assert all(np.array_equal(a, b) for a, b in zip((fraction, population, liquid), expected))
            hot = state[:, 0] < 0.5 * ref.BOX[0]
            occupied = population >= 10
            regions = {"hot": occupied & (cell_x < 4), "cold": occupied & (cell_x >= 5)}
            aggregate = {key: liquid[mask].sum() / population[mask].sum() for key, mask in regions.items()}
            columns = [
                liquid[occupied & (cell_x == x)].sum() / max(1, population[occupied & (cell_x == x)].sum())
                for x in range(ref.GRID)
            ]
            summary[run_name, step] = dict(
                state=state, q=q, hot=hot, aggregate=aggregate, fraction=fraction, regions=regions
            )
            print(
                f"melting[{run_name} step={step}] T_hot={ref.kinetic_temperature(state[hot]):.1f} "
                f"T_cold={ref.kinetic_temperature(state[~hot]):.1f} q_hot={q[hot].mean():.3f} "
                f"q_cold={q[~hot].mean():.3f} liquid_hot={aggregate['hot']:.3f} "
                f"liquid_cold={aggregate['cold']:.3f} liquid_by_ix=[{' '.join(f'{c:.2f}' for c in columns)}]"
            )
    # Both runs are the same trajectory until the grid changes.
    assert np.array_equal(summary["250K", 1000]["state"], summary["heated", 1000]["state"])
    control, heated = summary["250K", 3000], summary["heated", 3000]
    # 250 K keeps ice Ih. The cold cell band used for the local comparison
    # below mostly contains surface molecules at this box width.
    assert control["q"].mean() > 0.88, control["q"].mean()
    assert (control["q"] < ref.LIQUID_ORDER).mean() < 0.2
    # The heated cells melt ...
    hot_cells = heated["fraction"][heated["regions"]["hot"]]
    assert heated["q"][heated["hot"]].mean() < 0.75
    assert heated["aggregate"]["hot"] > 0.5 and np.median(hot_cells) > 500, heated["aggregate"]
    assert (hot_cells > 300).mean() > 0.95
    assert heated["aggregate"]["hot"] > control["aggregate"]["hot"] + 0.4
    # ... while the cells kept at 250 K, one cell away from them, stay ice.
    assert heated["aggregate"]["cold"] < control["aggregate"]["cold"] + 0.1, (heated["aggregate"], control["aggregate"])
    assert heated["q"][~heated["hot"]].mean() > 0.85
    print(
        f"melting N={ref.PARTICLES} steps=1000+2000 dt={DT:g}fs friction=0.01/fs "
        f"hot_cells={int(heated['regions']['hot'].sum())} median_hot_cell={np.median(hot_cells):.0f} "
        f"hot_cells_above_300={(hot_cells > 300).mean():.2f}"
    )


DYNAMICS = {"nve": check_nve, "langevin": check_langevin, "melting": check_melting}


def kernels(args):
    device = Device(args.output, args.runner)
    for name in args.check or CHECKS:
        CHECKS[name](device)


def dynamics(args):
    device = Device(args.output, args.runner)
    for name in args.check or DYNAMICS:
        DYNAMICS[name](device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    for option in ["cmake", "generator", "make-program", "compiler", "clang", "llvm-link"]:
        build_parser.add_argument(f"--{option}", required=True)
    build_parser.add_argument("--output", required=True, type=Path)
    for command, checks in [("kernels", CHECKS), ("dynamics", DYNAMICS)]:
        run_parser = commands.add_parser(command)
        run_parser.add_argument("--runner", required=True)
        run_parser.add_argument("--output", required=True, type=Path)
        run_parser.add_argument("--check", action="append", choices=sorted(checks))
    args = parser.parse_args()
    if args.command == "build":
        build(args)
    elif args.command == "kernels":
        kernels(args)
    else:
        dynamics(args)


if __name__ == "__main__":
    main()
