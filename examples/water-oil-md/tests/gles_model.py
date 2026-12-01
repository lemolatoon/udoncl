"""Compare generated UdonCL kick and drift on GLES 3.1 with a scalar oracle."""

import argparse
import ctypes
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototype"))
from gles_probe import GL, draw, fragment, gles_context, program, texture


PARTICLES = 320
SEED = 7748
MASK = (1 << 32) - 1
LIMITS = (4.1, 5.7, 2.5)
DT = 0.012


def pcg(value):
    state = (value * 747796405 + 2891336453) & MASK
    mixed = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & MASK
    return (mixed >> 22) ^ mixed


def initial_state(wall_contact=True):
    particles = []
    for i in range(PARTICLES):
        row, depth_column = divmod(i, 40)
        depth, column = divmod(depth_column, 8)
        base = ((column - 3.5) * 1.06, -5.42 + row * 1.06, (depth - 2) * 1.055)
        key = SEED ^ ((i * 2654435761) & MASK)
        jitters = [0.031 * (2 * (pcg(key ^ salt) & 65535) / 65535 - 1)
                   for salt in (0x28a48749, 0x71162c4b, 0xb9739ec1)]
        position = tuple(a + b for a, b in zip(base, jitters))
        particles.append([*position, float(i >= 160), 0.0, 0.0, 0.0, 0.0])
    if wall_contact:
        particles[0][0] = 4.09
        particles[0][4] = 5.0
    return particles


def norm(vector):
    return math.sqrt(math.fsum(value * value for value in vector))


def bound(vector, maximum):
    size = norm(vector)
    return [component * maximum / size for component in vector] if size > maximum else vector


def cross(a, b):
    return tuple(a[(j + 1) % 3] * b[(j + 2) % 3] - a[(j + 2) % 3] * b[(j + 1) % 3]
                 for j in range(3))


def impulse(key):
    a, b = pcg(key), pcg(key ^ 0xb5297a4d)
    values = (a & 4095, (a >> 16) & 4095, b & 4095, (b >> 16) & 4095)
    return math.sqrt(3.0) * (math.fsum(values) - 8190.0) / 4096.0


def reference(state, time_step, motion):
    gravity, acceleration, omega, alpha = motion
    result = []
    damping = math.exp(-1.5 * DT)
    for i, particle in enumerate(state):
        r, species, v = particle[:3], particle[3], particle[4:7]
        mass = 1.55 if species == 0.0 else 0.90
        force = [0.0, 0.0, 0.0]
        for j, other in enumerate(state):
            if i == j:
                continue
            offset = [r[axis] - other[axis] for axis in range(3)]
            distance_squared = math.fsum(value * value for value in offset)
            if distance_squared < 6.25:
                attraction = 1.0 if species == other[3] else 0.45
                radius = math.sqrt(max(distance_squared, 0.86 ** 2))
                radial_slope = 24.0 * (attraction / radius ** 7 - 2.0 / radius ** 13)
                for axis in range(3):
                    force[axis] -= radial_slope * offset[axis] / radius
        rotating = list(zip(cross(alpha, r), cross(omega, cross(omega, r)), cross(omega, v)))
        shake = bound([a - e - c - 2.0 * k for a, (e, c, k) in zip(acceleration, rotating)], 42.0)
        key = (SEED ^ (time_step * 2654435761) ^ (i * 2246822519)) & MASK
        noise = [impulse(key ^ salt) for salt in (0x68e31da4, 0x1b56c4e9, 0x9e3779b9)]
        thermal = math.sqrt(0.60 * (1.0 - damping * damping) / mass)
        velocity = bound([
            damping * (v[j] + DT * (force[j] / mass + gravity[j] + shake[j]))
            + thermal * noise[j]
            for j in range(3)
        ], 8.0)
        position = [r[j] + DT * velocity[j] for j in range(3)]
        for j, wall in enumerate(LIMITS):
            if abs(position[j]) > wall:
                position[j] = math.copysign(2.0 * wall - abs(position[j]), position[j])
                velocity[j] *= -0.70
        result.append([*position, species, *velocity, 0.0])
    return result


def artifact_kernels(artifact, output):
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"] and manifest["program"]["texel_format"] == "rgba32_float"
    kernels = {kernel["name"]: kernel for kernel in manifest["device"]["kernels"]}
    assert set(kernels) >= {"water_oil_kick", "water_oil_drift"}
    assert kernels["water_oil_kick"]["global_size"] == [4 * PARTICLES, 1, 1]
    assert kernels["water_oil_drift"]["global_size"] == [8 * PARTICLES, 1, 1]
    sites = [site for site in manifest["dispatch_sites"]
             if site["kernel_id"] in {kernels[name]["id"] for name in ("water_oil_kick", "water_oil_drift")}]
    assert len(sites) == 4
    for name in ("water_oil_kick", "water_oil_drift"):
        shader = artifact / "kernels" / f"kernel_{kernels[name]['id']}.hlsl"
        yield fragment(shader.read_text(encoding="utf-8"), name, output)


def check(args):
    args.output.mkdir(parents=True, exist_ok=True)
    kick_hlsl, drift_hlsl = artifact_kernels(args.artifact, args.output)
    upright = (0.0, -3.924, 0.0)
    still = (0.0, 0.0, 0.0)
    tilt = (-1.962, -3.924 * math.sqrt(0.75), 0.0)
    motions = {
        "translation": (upright, (-2.0, 3.0, -1.0), still, still),
        "rotation start": (upright, still, (0.1, -0.2, 0.3), (0.4, 0.5, 2.0)),
        "rotation stop": (upright, still, (0.1, -0.2, 0.3), (-0.4, -0.5, -2.0)),
        "stationary tilt": (tilt, still, still, still),
        "capped shake": (upright, (120.0, 37.0, -101.0), (7.0, 6.0, -7.0), (5.0, -45.5, 12.0)),
    }
    with gles_context():
        kick = program(kick_hlsl)
        drift = program(drift_hlsl)
        velocity = texture(PARTICLES, 1, GL.GL_RGBA32F)
        state_b = texture(2 * PARTICLES, 1, GL.GL_RGBA32F)
        words = ctypes.c_float * (8 * PARTICLES)
        particle_source = "_VRC_InputSPIRV_Cross_DummySampler"
        for case, motion in motions.items():
            initial = initial_state()
            state_a = texture(2 * PARTICLES, 1, GL.GL_RGBA32F,
                              words(*(value for particle in initial for value in particle)))
            for step in range(2):
                inputs = {f"_VRC_Arg{arg}": value
                          for arg, value in enumerate([*sum(motion, ()), step, SEED], start=2)}
                draw(kick, PARTICLES, 1, velocity, {particle_source: state_a}, inputs)
                draw(drift, 2 * PARTICLES, 1, state_b,
                     {particle_source: state_a, "_VRC_Input1": velocity})
                state_a, state_b = state_b, state_a
                initial = reference(initial, step, motion)
            actual = words()
            GL.glReadPixels(0, 0, 2 * PARTICLES, 1, GL.GL_RGBA, GL.GL_FLOAT, actual)
            expected = [value for particle in initial for value in particle]
            assert all(math.isfinite(value) for value in actual), case
            largest_error = max(abs(a - b) for a, b in zip(actual, expected))
            assert largest_error < 0.00004, (case, largest_error)
            assert actual[4] < 0.0, f"{case} must hit the right wall, then move inward"
            assert tuple(actual[3::8]) == tuple(expected[3::8]), case
            print(f"{case}: two-step maximum error {largest_error:.3g}")
            GL.glDeleteTextures([state_a])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    check(parser.parse_args())
