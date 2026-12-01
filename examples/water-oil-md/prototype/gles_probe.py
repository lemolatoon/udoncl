"""Run the isolated water/oil probe on a surfaceless OpenGL ES driver.

Pass the UdonCL Unity artifact and a dedicated output directory. Requires
Python PyOpenGL, EGL/GLES, glslangValidator and SPIRV-Cross on PATH.
"""

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import re
import struct
import subprocess

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")

from OpenGL import EGL, GL


VERTEX = """#version 310 es
void main() {
    vec2 corner = vec2(gl_VertexID == 2 ? 3.0 : -1.0,
                       gl_VertexID == 1 ? 3.0 : -1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
}
"""


def fragment(source, stem, output):
    hlsl = output / f"{stem}.frag.hlsl"
    spirv = output / f"{stem}.spv"
    glsl = output / f"{stem}.gles"
    hlsl.write_text(source, encoding="utf-8")
    subprocess.run(
        ["glslangValidator", "-D", "-V", "-S", "frag", "-e", "frag",
         "--auto-map-bindings", "--auto-map-locations", hlsl, "-o", spirv],
        check=True,
    )
    translated = subprocess.check_output(
        ["spirv-cross", spirv, "--es", "--version", "310",
         "--glsl-emit-ubo-as-plain-uniforms"], text=True
    )
    glsl.write_text(translated, encoding="utf-8")
    return translated


def shader(kind, source):
    handle = GL.glCreateShader(kind)
    GL.glShaderSource(handle, source)
    GL.glCompileShader(handle)
    if not GL.glGetShaderiv(handle, GL.GL_COMPILE_STATUS):
        raise RuntimeError(GL.glGetShaderInfoLog(handle).decode())
    return handle


def program(source):
    handle = GL.glCreateProgram()
    shaders = [shader(GL.GL_VERTEX_SHADER, VERTEX), shader(GL.GL_FRAGMENT_SHADER, source)]
    for stage in shaders:
        GL.glAttachShader(handle, stage)
    GL.glLinkProgram(handle)
    if not GL.glGetProgramiv(handle, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(handle).decode())
    for stage in shaders:
        GL.glDeleteShader(stage)
    return handle


def texture(width, height, storage, pixels=None):
    handle = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, handle)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, storage, width, height, 0, GL.GL_RGBA,
                    GL.GL_UNSIGNED_BYTE if storage == GL.GL_RGBA8 else GL.GL_FLOAT,
                    pixels)
    return handle


def draw(compiled, width, height, output, sources, uniforms=None):
    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0,
                              GL.GL_TEXTURE_2D, output, 0)
    status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
    if status != GL.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError(f"Incomplete framebuffer: 0x{status:x}")
    GL.glViewport(0, 0, width, height)
    GL.glUseProgram(compiled)
    unit = 0
    for index in range(GL.glGetProgramiv(compiled, GL.GL_ACTIVE_UNIFORMS)):
        name, _, kind = GL.glGetActiveUniform(compiled, index)
        name = bytes(name).split(b"\0", maxsplit=1)[0].decode()
        location = GL.glGetUniformLocation(compiled, name)
        if kind == GL.GL_SAMPLER_2D:
            matches = [source for label, source in sources.items() if label in name]
            if len(matches) != 1:
                raise RuntimeError(f"Unexpected sampler {name}")
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, matches[0])
            GL.glUniform1i(location, unit)
            unit += 1
        elif uniforms:
            field = name.rsplit(".", 1)[-1]
            if field in uniforms:
                if kind == GL.GL_FLOAT:
                    GL.glUniform1f(location, uniforms[field])
                elif kind == GL.GL_INT:
                    GL.glUniform1i(location, uniforms[field])
                else:
                    raise RuntimeError(f"Unexpected uniform type for {name}")
    GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)


def pixels(width, height):
    result = ctypes.create_string_buffer(width * height * 4)
    GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, result)
    return result.raw


def state():
    return [
        (x + (0.12 if layer % 2 else -0.12), y, z, float(layer >= 2))
        for layer, y in enumerate((-2.4, -1.3, -0.2, 0.9))
        for z in (-0.54, 0.54)
        for x in (-0.56, 0.56)
    ]


def reference(particles):
    for i, (x, y, z, species) in enumerate(particles):
        force = [0.0, 0.0, 0.0]
        for j, (u, v, w, other) in enumerate(particles):
            delta = x - u, y - v, z - w
            radius_squared = sum(axis * axis for axis in delta)
            if i != j and 0.25 < radius_squared < 6.25:
                inv2 = 1.0 / radius_squared
                inv6 = inv2 ** 3
                attraction = 1.0 if species == other else 0.25
                scale = 24.0 * inv2 * inv6 * (2.0 * inv6 - attraction)
                for axis in range(3):
                    force[axis] += scale * delta[axis]
        scale = 0.0002 * (0.8 if species == 0.0 else 1.25)
        yield x + scale * force[0], y + scale * force[1] - 0.0003, z + scale * force[2], species


@contextmanager
def gles_context():
    display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    EGL.eglInitialize(display, None, None)
    EGL.eglBindAPI(EGL.EGL_OPENGL_ES_API)
    attributes = (EGL.EGLint * 5)(EGL.EGL_RENDERABLE_TYPE, 0x0040,
                                 EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT, EGL.EGL_NONE)
    config_count = EGL.EGLint()
    configs = (EGL.EGLConfig * 1)()
    EGL.eglChooseConfig(display, attributes, configs, 1, config_count)
    assert config_count.value
    parameters = (EGL.EGLint * 3)(EGL.EGL_CONTEXT_CLIENT_VERSION, 3, EGL.EGL_NONE)
    context = EGL.eglCreateContext(display, configs[0], EGL.EGL_NO_CONTEXT, parameters)
    EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, context)
    try:
        print(f"{GL.glGetString(GL.GL_RENDERER).decode()} / {GL.glGetString(GL.GL_VERSION).decode()}")
        GL.glBindVertexArray(GL.glGenVertexArrays(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, GL.glGenFramebuffers(1))
        yield
    finally:
        EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
        EGL.eglDestroyContext(display, context)
        EGL.eglTerminate(display)


def run(args):
    manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ready_for_unity"] and manifest["program"]["texel_format"] == "rgba32_float"
    [kernel] = manifest["device"]["kernels"]
    hlsl = (args.artifact / "kernels" / f"kernel_{kernel['id']}.hlsl").read_text()
    transfer = (args.artifact / "buffer-copy.shader").read_text()
    passes = re.findall(r"HLSLPROGRAM(.*?)ENDHLSL", transfer, re.DOTALL)
    assert len(passes) == 3
    shim = "struct v2f_img { float4 pos : SV_POSITION; };\n"
    transfer_hlsl = [shim + re.sub(r"^\s*#.*$", "", part, flags=re.MULTILINE) for part in passes]
    liquid = Path(__file__).with_name("LiquidField.hlsl").read_text()
    liquid += """
float _EyeOffset;
float4 frag(float4 position : SV_POSITION) : SV_Target {
    float2 xy = position.xy / float2(40.0, 48.0) * 2.0 - 1.0;
    float3 eye = float3(_EyeOffset, 0.0, -7.0);
    float3 aim = float3(xy.x * 2.2, xy.y * 3.0, 0.0);
    return ProbeLiquid(eye, normalize(aim - eye));
}
"""
    sources = [hlsl, *transfer_hlsl, liquid]
    names = ["kernel", "upload", "copy", "readback", "liquid"]
    args.output.mkdir(parents=True, exist_ok=True)
    translations = [fragment(source, name, args.output) for source, name in zip(sources, names)]

    with gles_context():
        simulate, upload, copy, readback, render = [program(source) for source in translations]
        original = state()
        packed = b"".join(struct.pack("<4f", *particle) for particle in original)
        upload_bytes = texture(64, 1, GL.GL_RGBA8, packed)
        read_bytes = texture(64, 1, GL.GL_RGBA8)
        uploaded = texture(16, 1, GL.GL_RGBA32F)
        copied = texture(16, 1, GL.GL_RGBA32F)
        advanced = texture(16, 1, GL.GL_RGBA32F)
        draw(upload, 16, 1, uploaded, {"_MainTex": upload_bytes, "_VRC_TransferPrevious": copied})
        draw(copy, 16, 1, copied, {"_MainTex": uploaded, "_VRC_TransferPrevious": advanced})
        draw(readback, 64, 1, read_bytes, {"_MainTex": copied})
        assert pixels(64, 1) == packed, "RGBA8 → RGBA32F → RGBA32F → RGBA8 round trip"
        draw(simulate, 16, 1, advanced, {"_VRC_Input": copied})
        draw(readback, 64, 1, read_bytes, {"_MainTex": advanced})
        actual = struct.iter_unpack("<4f", pixels(64, 1))
        largest_error = max(abs(x - y) for a, b in zip(actual, reference(original)) for x, y in zip(a, b))
        assert largest_error < 0.000002, largest_error
        print(f"Transfer was bit-exact for all 64 words. Particle error {largest_error:.3g}.")

        image = texture(40, 48, GL.GL_RGBA8)
        images = []
        for eye in (-0.25, 0.25):
            draw(render, 40, 48, image, {"_Particles": advanced}, {"_EyeOffset": eye})
            data = pixels(40, 48)
            colors = list(struct.iter_unpack("4B", data))
            assert any(alpha > 100 and blue > red for red, _, blue, alpha in colors)
            assert any(alpha > 100 and red > blue for red, _, blue, alpha in colors)
            assert any(alpha == 0 for _, _, _, alpha in colors)
            images.append(data)
        assert images[0] != images[1], "the two views should have parallax"
        print("Liquid rendered water, oil, and transparent headspace from both view positions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
