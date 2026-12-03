"""Compile an ONNX model to an ONNX Host and run its Device work natively.

A model goes through scripts/compile_onnx_mlir.py --lower-to-host. The
generated Create, BindMemory and Run of the finalized module are interpreted
(onnx_host_interpreter.py), which records the Device work of every run as a
trace, and onnx-host-trace executes the trace: synthesized kernels on the
native fragment renderer from the HLSL udonclc emits for them, library
kernels as their CPU builds.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from onnx_host_interpreter import Host, Pointer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# A quiet NaN that no kernel produces; fills every buffer before a run.
POISON = 0x7FC00001


DEVICE_VARIABLE = "UDONCL_NATIVE_D3D11_DEVICE"


def hardware_device(environment=None, platform=None):
    """The UDONCL_NATIVE_D3D11_DEVICE of a native run that must use the GPU.

    A large model (a full-width SD UNet, VAE or CLIP at its real size) does
    not finish on the WARP software device, so its runs take the hardware
    adapter: "hardware" unless the environment already names one as
    "hardware:NAME". WARP, any other value and platforms without the D3D11
    renderer are refused rather than run where they cannot finish. The
    renderer itself fails when no hardware adapter exists; nothing falls
    back to WARP. Every other native run keeps the WARP default.
    """
    environment = os.environ if environment is None else environment
    platform = sys.platform if platform is None else platform
    if platform != "win32":
        raise RuntimeError("a large model's native run needs the Windows D3D11 hardware renderer")
    value = environment.get(DEVICE_VARIABLE, "")
    if value in ("", "hardware") or (value.startswith("hardware:") and len(value) > len("hardware:")):
        return value or "hardware"
    raise RuntimeError(
        f"{DEVICE_VARIABLE}={value!r}: a large model's native run needs the hardware adapter "
        "(hardware or hardware:NAME); WARP cannot finish it"
    )


def float_words(values):
    return list(struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values)))


def as_float(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def read_words(path):
    data = Path(path).read_bytes()
    return list(struct.unpack(f"<{len(data) // 4}I", data))


class Harness:
    """The tools of one native test and its output directory."""

    def __init__(self, compiler, optimizer, frontend, runner, output, device=None):
        """`device`, when given, is the UDONCL_NATIVE_D3D11_DEVICE of the
        runs (see hardware_device); otherwise the environment's, WARP by
        default."""
        self.compiler = compiler
        self.optimizer = optimizer
        self.frontend = frontend
        self.runner = runner
        self.output = Path(output)
        self.environment = dict(os.environ)
        if device is not None:
            self.environment[DEVICE_VARIABLE] = device
        if sys.platform != "win32":
            icds = list(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
            assert icds, "install mesa-vulkan-drivers and libvulkan-dev"
            self.environment["VK_DRIVER_FILES"] = self.environment["VK_ICD_FILENAMES"] = str(icds[0])
        vertex = self.output / "fullscreen.hlsl"
        vertex.write_text(
            "float4 vert(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n",
            encoding="utf-8",
        )
        self.vertex_shader = self.spirv(vertex, "vert")

    def run(self, command, timeout=600, **kwargs):
        result = subprocess.run(
            [str(value) for value in command],
            text=True,
            capture_output=True,
            env=self.environment,
            timeout=timeout,
            **kwargs,
        )
        assert result.returncode == 0, (command, result.stdout, result.stderr)
        return result

    def spirv(self, asset, stage):
        """The fragment or vertex shader in the form the native renderer takes."""
        if sys.platform == "win32":
            return asset
        glslang = shutil.which("glslangValidator")
        assert glslang, "install glslang-tools"
        binary = asset.with_suffix(".spv")
        self.run([glslang, "-D", "-V", "-S", stage, "-e", stage, "--auto-map-locations", asset, "-o", binary])
        return binary

    def compile_library(self, model, name, arguments):
        """The finalized Host module of `model` and its fused kernels.

        Returns the interpreted Host, the `fused` trace lines of its
        synthesized kernels and the names of its partial-output kernels.
        """
        host = self.output / f"{name}.mlir"
        static_data = self.output / f"{name}-static"
        self.run(
            [
                sys.executable,
                ROOT / "scripts/compile_onnx_mlir.py",
                model,
                "-o",
                host,
                "--frontend",
                self.frontend,
                *arguments,
                "--lower-to-host",
                "--static-data-directory",
                static_data,
            ]
        )
        return self.load_library(host, static_data, name)

    def load_library(self, host, static_data, name):
        """The interpreted Host of a finalized Host module `host` (as
        udoncl_add_onnx_host_library or compile_library writes it, with its
        static data directory), its fused kernel lines and partial-output
        kernel names."""
        generic = self.output / f"{name}.generic.mlir"
        pretty = self.output / f"{name}.pretty.mlir"
        self.run([self.optimizer, host, "--mlir-print-op-generic", "-o", generic])
        self.run([self.optimizer, host, "-o", pretty])
        text = pretty.read_text(encoding="utf-8")
        kernels = []
        partial = []
        if "gpu.module @udononnx_fused_kernels {" in text:
            start = text.index("gpu.module @udononnx_fused_kernels {")
            depth = 0
            for end in range(text.index("{", start), len(text)):
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                if depth == 0:
                    break
            carrier = self.output / f"{name}-kernels.mlir"
            carrier.write_text(text[start : end + 1] + "\n", encoding="utf-8")
            # The partial-output kernels: an in-place Concat writes only new rows.
            partial = re.findall(r"gpu\.func @(\w+)\(.*vrc\.output_granule", text[start : end + 1])
            for index, match in enumerate(
                re.finditer(
                    r"gpu\.func @(\w+)\((.*?)\) kernel attributes \{(.*?)known_grid_size = array<i32: (\d+), (\d+), (\d+)>",
                    carrier.read_text(encoding="utf-8"),
                )
            ):
                kernel, kernel_arguments, _, width, height, depth_ = match.groups()
                sizes = [int(size) for size in re.findall(r"memref<(\d+)xf32>", kernel_arguments)]
                scalars = len(re.findall(r":\s*i32", kernel_arguments))
                width, height = int(width), int(height)
                assert int(depth_) == 1 and sizes[-1] == width * height, (kernel, sizes)
                config = self.output / f"{name}-{kernel}.json"
                kernel_id = 4096 + index
                config.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "profile": "gather-f32",
                            "local_size": [1, 1, 1],
                            "global_offset": [0, 0, 0],
                            "kernel": kernel,
                            "kernel_id": kernel_id,
                            "words": width * height,
                            "global_size": [width, height, 1],
                            "input_words": sizes[:-1],
                        }
                    ),
                    encoding="utf-8",
                )
                bundle = self.output / f"{name}-{kernel}-bundle"
                self.run(
                    [
                        self.compiler,
                        "--emit-native-device-bundle",
                        config,
                        "--device-mlir",
                        carrier,
                        "-o",
                        bundle,
                    ]
                )
                fragment = self.spirv(bundle / f"kernels/kernel_{kernel_id}.hlsl", "frag")
                # The longest input: the renderer's input textures hold it.
                longest = max(sizes[:-1], default=width * height)
                kernels.append(
                    f"fused {kernel} {fragment} {width * height} {width} {height} {len(sizes) - 1} {scalars} {longest}"
                )
        return Host(generic.read_text(encoding="utf-8"), Path(static_data).as_posix()), kernels, partial


class Session:
    """One interpreted Host and the trace of everything it ran."""

    def __init__(self, harness, name, host, kernels):
        self.harness = harness
        self.name = name
        self.host = host
        self.lines = [f"vertex {harness.vertex_shader}", *kernels]
        self.saves = []
        self.queue = Pointer("opaque", 0x51)
        assert host.call("udononnxGeneratedCreate", 0, self.queue) == 0
        self.flush()

    def flush(self):
        for entry in self.host.trace:
            if entry[0] == "buffer":
                self.lines.append(f"buffer {entry[1]:x} {entry[2]}")
            elif entry[0] == "words":
                self.lines.append(f"words {entry[1]:x} {len(entry[2])} " + " ".join(f"{word:x}" for word in entry[2]))
            elif entry[0] == "load":
                self.lines.append(f"load {entry[1]:x} {entry[3]} {entry[2]}")
            elif entry[0] == "dispatch":
                self.lines.append(f"dispatch {entry[1]} {len(entry[2])} " + " ".join(f"{word:x}" for word in entry[2]))
            elif entry[0] == "copy":
                self.lines.append(
                    "copy " + " ".join(f"{value:x}" if index < 2 else str(value) for index, value in enumerate(entry[1:]))
                )
            else:
                raise AssertionError(entry)
        self.host.trace.clear()

    def buffer(self, words, contents=None, poison=True):
        pointer = self.host.create_buffer(words)
        self.flush()
        if poison:
            self.lines.append(f"fill {pointer.key:x} {POISON:x}")
        if contents is not None:
            self.lines.append(f"words {pointer.key:x} {len(contents)} " + " ".join(f"{word:x}" for word in contents))
        return pointer

    def bind(self, output_, index, pointer, extent=0, pitch=0):
        return self.host.call("udononnxGeneratedBindMemory", 0, output_, index, pointer, extent, pitch)

    def run(self):
        status = self.host.call("udononnxGeneratedRun", 0, self.queue, Pointer("alloca", 0))
        self.flush()
        return status

    def save(self, pointer, words, label):
        path = self.harness.output / f"{self.name}-{label}.bin"
        self.lines.append(f"save {pointer.key:x} {words} {path}")
        self.saves.append(path)
        return path

    def execute(self):
        trace = self.harness.output / f"{self.name}.trace"
        trace.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        result = self.harness.run([self.harness.runner, trace])
        print(f"{self.name}: {result.stdout.strip()}")
        return result
