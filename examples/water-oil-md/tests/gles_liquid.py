"""Exercise the real simulation, density atlas, and liquid renderer on GLES."""

import argparse
import ctypes
import json
import math
from pathlib import Path
import struct
import zlib

from gles_model import PARTICLES, SEED, initial_state
from gles_probe import GL, draw, fragment, gles_context, pixels, program, texture


WIDTH, HEIGHT = 96, 116
FIELD = (12, 16, 8)
VOXELS = math.prod(FIELD)
HALF = (4.4, 6.0, 2.8)
INPUT = "_VRC_InputSPIRV_Cross_DummySampler"
REST = ((0.0, -3.924, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def trace_motion(time):
    def wave(amplitude, frequency, phase):
        omega = math.tau * frequency
        angle = omega * time + phase
        envelope = math.sin(math.pi * time / 2.0) ** 2
        rate = 0.5 * math.pi * math.sin(math.pi * time)
        acceleration = 0.5 * math.pi ** 2 * math.cos(math.pi * time)
        sin, cos = math.sin(angle), math.cos(angle)
        return (
            amplitude * envelope * sin,
            amplitude * (rate * sin + envelope * omega * cos),
            amplitude * ((acceleration - envelope * omega ** 2) * sin + 2 * rate * omega * cos),
        )

    angle, spin, spin_acceleration = wave(2.55, 2.44, 2.70)
    ax = -0.4 * wave(0.2482, 2.1, 0.0)[2]
    ay = -0.4 * wave(0.1460, 1.9, 0.75)[2]
    az = -0.4 * wave(0.0730, 2.6, 0.0)[2]
    s, c = math.sin(angle), math.cos(angle)
    return (
        (-3.924 * s, -3.924 * c, 0.0),
        (c * ax + s * ay, -s * ax + c * ay, az),
        (0.0, 0.0, spin * 0.1),
        (0.0, 0.0, spin_acceleration * 0.01),
    )


def float_texture_pixels(width):
    result = (ctypes.c_float * (width * 4))()
    GL.glReadPixels(0, 0, width, 1, GL.GL_RGBA, GL.GL_FLOAT, result)
    assert all(math.isfinite(value) for value in result)
    return result


def density_reference(voxel, particles):
    x = voxel % FIELD[0]
    y = (voxel // FIELD[0]) % FIELD[1]
    z = voxel // (FIELD[0] * FIELD[1])
    location = [half * (2 * index / (size - 1) - 1)
                for index, size, half in zip((x, y, z), FIELD, HALF)]
    result = [0.0, 0.0]
    for i in range(0, len(particles), 8):
        distance = math.dist(location, particles[i:i + 3])
        weight = max(0.0, 1.0 - (distance / 1.45) ** 2) ** 2
        result[int(particles[i + 3])] += weight
    return result


def field_statistics(field):
    water = field[0::4]
    oil = field[1::4]
    heights = [2 * HALF[1] * ((i // FIELD[0]) % FIELD[1]) / (FIELD[1] - 1)
               for i in range(VOXELS)]
    overlap = 2 * sum(min(a, b) for a, b in zip(water, oil)) / (sum(water) + sum(oil))
    gap = (sum(oil[i] * heights[i] for i in range(VOXELS)) / sum(oil)
           - sum(water[i] * heights[i] for i in range(VOXELS)) / sum(water))
    return overlap, gap


def write_png(path, data):
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)))

    rows = []
    for y in range(HEIGHT - 1, -1, -1):
        rows.append(b"\0" + data[y * WIDTH * 4:(y + 1) * WIDTH * 4])
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", WIDTH, HEIGHT, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


def display_stats(raw):
    blue = []
    amber = []
    for index, (r, _, b, a) in enumerate(struct.iter_unpack("4B", raw)):
        if a > 160 and b > 1.35 * r:
            blue.append(index // WIDTH)
        if a > 160 and r > 1.35 * b:
            amber.append(index // WIDTH)
    assert len(blue) > 0.09 * WIDTH * HEIGHT
    assert len(amber) > 0.09 * WIDTH * HEIGHT
    assert sum(a < 4 for a in raw[3::4]) > 0.15 * WIDTH * HEIGHT
    return sum(amber) / len(amber) - sum(blue) / len(blue)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"]
    kernels = {kernel["name"]: kernel["id"] for kernel in manifest["device"]["kernels"]}
    names = ("water_oil_kick", "water_oil_drift", "water_oil_density", "water_oil_measure")
    sources = []
    for name in names:
        kernel = args.artifact / "kernels" / f"kernel_{kernels[name]}.hlsl"
        sources.append(fragment(kernel.read_text(encoding="utf-8"), name, args.output))
    liquid = Path(__file__).resolve().parents[1] / "unity" / "WaterOilLiquidField.hlsl"
    wrapper = """
float _EyeOffset;
float4 frag(float4 p : SV_POSITION) : SV_Target {
    float2 uv = p.xy / float2(96.0, 116.0) * 2.0 - 1.0;
    float3 eye = float3(_EyeOffset, 0.0, -12.0);
    float3 aim = float3(uv * float2(4.0, 5.4), 0.0);
    return TraceLiquid(eye, normalize(aim - eye));
}
"""
    display_source = fragment(liquid.read_text(encoding="utf-8") + wrapper, "liquid", args.output)

    with gles_context():
        kick, drift, density, measure = [program(source) for source in sources]
        display = program(display_source)
        input_words = (ctypes.c_float * (8 * PARTICLES))(
            *(value for particle in initial_state(wall_contact=False) for value in particle)
        )
        state = texture(2 * PARTICLES, 1, GL.GL_RGBA32F, input_words)
        scratch = texture(2 * PARTICLES, 1, GL.GL_RGBA32F)
        velocity = texture(PARTICLES, 1, GL.GL_RGBA32F)
        atlas = texture(VOXELS, 1, GL.GL_RGBA32F)
        summary = texture(1, 1, GL.GL_RGBA32F)
        target = texture(WIDTH, HEIGHT, GL.GL_RGBA8)
        reference_images = {}
        rest_mixing = 0.0
        for step in range(270):
            motion = REST if step < 90 else trace_motion((step - 90) / 180)
            values = [*sum(motion, ()), step, SEED]
            uniforms = {f"_VRC_Arg{arg}": value for arg, value in enumerate(values, start=2)}
            draw(kick, PARTICLES, 1, velocity, {INPUT: state}, uniforms)
            draw(drift, 2 * PARTICLES, 1, scratch, {INPUT: state, "_VRC_Input1": velocity})
            state, scratch = scratch, state
            if step not in (89, 269):
                continue
            stage = "rest" if step == 89 else "disturbed"
            particles = float_texture_pixels(2 * PARTICLES)
            draw(density, VOXELS, 1, atlas, {INPUT: state})
            field = float_texture_pixels(VOXELS)
            density_error = 0.0
            for voxel in range(VOXELS):
                expected = density_reference(voxel, particles)
                density_error = max(density_error,
                                    *(abs(field[4 * voxel + i] - expected[i]) for i in range(2)))
            assert density_error < 0.00004, density_error
            draw(measure, 1, 1, summary, {INPUT: atlas})
            overlap, gap = float_texture_pixels(1)[:2]
            assert all(abs(a - b) < 0.0001 for a, b in zip((overlap, gap), field_statistics(field)))
            if stage == "rest":
                rest_mixing = overlap
            else:
                assert overlap > rest_mixing + 0.01, (overlap, rest_mixing)
            print(f"{stage}: density error={density_error:.3g}, overlap={overlap:.4f}, height gap={gap:.4f}")
            eyes = []
            for eye, offset in (("left", -0.24), ("right", 0.24)):
                draw(display, WIDTH, HEIGHT, target, {"_DensityField": atlas}, {"_EyeOffset": offset})
                raw = pixels(WIDTH, HEIGHT)
                separation = display_stats(raw)
                if stage == "rest":
                    assert separation > 18.0
                    reference_images[eye] = raw
                else:
                    changed = sum(abs(a - b) > 32 for a, b in zip(raw, reference_images[eye]))
                    assert changed > 0.08 * len(raw)
                eyes.append(raw)
                write_png(args.output / f"{stage}-{eye}.png", raw)
            assert eyes[0] != eyes[1], "the two viewpoints should show parallax"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
