"""Compile an ONNX model to an ONNX Host and run its Device work natively.

A model goes through scripts/compile_onnx_mlir.py --lower-to-host. The
generated Create, BindMemory and Run of the finalized module are interpreted
(onnx_host_interpreter.py), which records the Device work of every run as a
trace, and onnx-host-trace executes the trace: synthesized kernels on the
native fragment renderer from the HLSL udonclc emits for them, and library
kernels from the HLSL a Unity build of the Host gets for them
(Harness.library_kernels) where the Device buffers stay on a hardware D3D11
adapter (on WARP too with UDONCL_NATIVE_LIBRARY_GPU=1), or as their CPU
builds (on WARP, elsewhere, and with UDONCL_NATIVE_LIBRARY_GPU=0).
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


ATTRIBUTE_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
ATTRIBUTE_KEY = re.compile(r'"(?:[^"\\]|\\.)*"|[\w.$-]+')
ATTRIBUTE_SCALAR = re.compile(r"(true|false)|(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(\s*:\s*\w+)?")


def parse_attribute(text, position):
    """The MLIR attribute at `position` of `text` as a JSON value (arrays,
    dictionaries, strings, booleans and numbers with an optional `: type`,
    as udonclc converts vrc.unity_device_kernels), and where it ends."""

    def skip(index):
        while text[index].isspace():
            index += 1
        return index

    index = skip(position)
    if text[index] in "[{":
        closing = "]" if text[index] == "[" else "}"
        values = [] if closing == "]" else {}
        index = skip(index + 1)
        while text[index] != closing:
            if closing == "}":
                key = ATTRIBUTE_KEY.match(text, index)
                index = skip(key.end())
                assert text[index] == "=", text[index : index + 40]
                value, index = parse_attribute(text, index + 1)
                name = key.group(0)
                values[json.loads(name) if name.startswith('"') else name] = value
            else:
                value, index = parse_attribute(text, index)
                values.append(value)
            index = skip(index)
            if text[index] == ",":
                index = skip(index + 1)
        return values, index + 1
    if text[index] == '"':
        string = ATTRIBUTE_STRING.match(text, index)
        return json.loads(string.group(0)), string.end()
    token = ATTRIBUTE_SCALAR.match(text, index)
    assert token, text[index : index + 40]
    if token.group(1):
        return token.group(1) == "true", token.end()
    number = token.group(2)
    value = float(number) if any(mark in number for mark in ".eE") else int(number)
    return value, token.end()


def float_words(values):
    return list(struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values)))


def as_float(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def read_words(path):
    data = Path(path).read_bytes()
    return list(struct.unpack(f"<{len(data) // 4}I", data))


class Harness:
    """The tools of one native test and its output directory."""

    def __init__(self, compiler, optimizer, frontend, runner, output, device=None, texel_format=None):
        """`device`, when given, is the UDONCL_NATIVE_D3D11_DEVICE of the
        runs (see hardware_device); otherwise the environment's, WARP by
        default. `texel_format` is the DEVICE_TEXEL_FORMAT of the Unity
        library the runs stand for: every kernel's HLSL is the one Unity gets
        in that format (rgba8_unorm by default, one word per texel, or
        rgba32_float, four)."""
        self.texel_format = texel_format or "rgba8_unorm"
        assert self.texel_format in ("rgba8_unorm", "rgba32_float"), self.texel_format
        self.texel_words = 4 if self.texel_format == "rgba32_float" else 1
        self.compiler = compiler
        self.optimizer = optimizer
        self.frontend = frontend
        self.runner = runner
        self.output = Path(output)
        self.environment = dict(os.environ)
        if device is not None:
            self.environment[DEVICE_VARIABLE] = device
        # The runs of a build tree share their compiled shaders: an arena
        # SGEMM takes the HLSL compiler about a minute.
        self.environment.setdefault(
            "UDONCL_NATIVE_SHADER_CACHE", str(Path(runner).resolve().parent / "onnx-host-trace-shaders")
        )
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
        for module in re.finditer(r"(?m)^  gpu\.module @(\w+)[^\n]*\{$", text):
            start = module.start()
            depth = 0
            for end in range(module.end() - 1, len(text)):
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                if depth == 0:
                    break
            carrier = self.output / f"{name}-{module[1]}.mlir"
            carrier.write_text(text[start : end + 1] + "\n", encoding="utf-8")
            # The partial-output kernels: an in-place Concat writes only new rows.
            partial.extend(re.findall(r"gpu\.func @(\w+)\(.*vrc\.output_granule", text[start : end + 1]))
            for match in re.finditer(
                r"(?m)gpu\.func @(\w+)\((.*?)\) kernel attributes \{([^\n]*)\} \{$",
                text[start : end + 1],
            ):
                kernel, kernel_arguments, attributes = match.groups()
                grid = re.search(r"known_grid_size = array<i32: (\d+), (\d+), (\d+)>", attributes)
                assert grid, (kernel, attributes)
                width, height, depth_ = map(int, grid.groups())
                sizes = [int(size) for size in re.findall(r"memref<(\d+)xf32>", kernel_arguments)]
                scalars = len(re.findall(r":\s*(?:i32|f32)\b", kernel_arguments))
                assert depth_ == 1 and sizes[-1] == width * height, (kernel, sizes)
                config = self.output / f"{name}-{kernel}.json"
                kernel_id = 4096 + len(kernels)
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
                            **self.texel_config(),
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
                explicit = re.search(
                    r"vrc\.device_partition_input_pitches = array<i32: ([^>]+)>", attributes
                )
                pitches = " " + explicit[1].replace(" ", "") if explicit else ""
                kernels.append(
                    f"fused {kernel} {fragment} {width * height} {width} {height} {len(sizes) - 1} {scalars} {longest}"
                    f" {self.texel_words}{pitches}"
                )
        kernels += self.library_kernels(host, name, len(kernels), text)
        return Host(generic.read_text(encoding="utf-8"), Path(static_data).as_posix()), kernels, partial

    def texel_config(self):
        """The texel_format entry of a kernel config (none for the default)."""
        return {} if self.texel_format == "rgba8_unorm" else {"texel_format": self.texel_format}

    def device_libraries(self):
        """The linked Device libraries next to the runner (tests/CMakeLists.txt
        builds them with it), or None where the runner draws no library
        kernel."""
        if sys.platform != "win32":
            return None
        runner = Path(self.runner).resolve()
        for directory in (runner.parent, runner.parent.parent):
            module = directory / "onnx-host-trace-device.bc"
            if module.exists():
                return module
        raise AssertionError(f"no onnx-host-trace-device.bc next to {runner}")

    def library_kernels(self, host, name, synthesized, text):
        """The `library` trace lines of the library Device kernels the Host
        module `host` (printed as `text`) dispatches: their HLSL is what a
        Unity build of the Host gets. vrc-describe-unity-device-kernels
        derives each kernel's Unity config from the Host's dispatch sites
        (after the synthesized kernels, numbered from 4096 as udonclc
        numbers them, are set apart) and udonclc imports the kernel from the
        linked Device libraries for it (--emit-native-device-bundle). A line
        names the dispatcher the trace names (`__vrc_opencl_dispatch_<name>`),
        whose call vrc-lower-opencl-aot-intrinsics turns into a dispatch of
        the kernel id in place. None without Device libraries
        (device_libraries)."""
        module = self.device_libraries()
        if module is None:
            return []
        described = self.output / f"{name}.described.mlir"
        options = "vrc-describe-unity-device-kernels"
        if synthesized:
            options += "=synthesized-kernel-ids=" + ",".join(str(4096 + index) for index in range(synthesized))
        self.run(
            [
                self.optimizer,
                host,
                "--vrc-assign-synthesized-kernel-ids=first-id=4096",
                "--vrc-lower-opencl-aot-intrinsics",
                f"--{options}",
                "-o",
                described,
            ]
        )
        described_text = described.read_text(encoding="utf-8")
        marker = "vrc.unity_device_kernels = "
        assert marker in described_text, f"{name}: no Unity Device kernels described"
        configs, _ = parse_attribute(described_text, described_text.index(marker) + len(marker))
        # The dispatcher of every kernel id: the n-th dispatcher call is the
        # n-th dispatch.
        calls = re.findall(r"\bcall @__vrc_opencl_dispatch_(\w+)\(", text)
        dispatches = re.findall(r"\bvrc\.dispatch %[^{\n]*\{[^\n]*?\bkernel_id = (\d+) : i32", described_text)
        assert len(calls) == len(dispatches), (name, len(calls), len(dispatches))
        dispatchers = {}
        for dispatcher, kernel_id in zip(calls, dispatches):
            assert dispatchers.setdefault(dispatcher, int(kernel_id)) == int(kernel_id), (name, dispatcher)
        lines = []
        for config in configs:
            kernel, kernel_id = config["kernel"], config["kernel_id"]
            config.update(self.texel_config())
            path = self.output / f"{name}-{kernel}.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            bundle = self.output / f"{name}-{kernel}-bundle"
            self.run([self.compiler, "--emit-native-device-bundle", path, "--device-llvm", module, "-o", bundle])
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            (entry,) = manifest["device"]["kernels"]
            (stage,) = entry["passes"]
            inputs, scalars, output_ = {}, {}, stage["output_arg"]
            for argument in entry["args"]:
                binding = argument.get("binding", "")
                if argument["kind"] == "buffer" and binding.startswith("_VRC_Input"):
                    inputs[int(binding[len("_VRC_Input") :] or 0)] = argument["index"]
                elif argument["kind"] != "buffer" and "scalar_payload_offset" in argument:
                    assert argument["byte_size"] == 4, (kernel, argument)
                    scalars[argument["scalar_payload_offset"] // 4] = argument["index"]
            assert sorted(inputs) == list(range(len(inputs))), (kernel, inputs)
            payload = entry["descriptor"]["scalar_payload_bytes"] // 4
            assert all(word < payload for word in scalars), (kernel, scalars)
            # The draw covers the target texture Unity draws (a launch of
            # [16384, 1] draws two rows of 8192 words); `width` counts words.
            texel_words = 4 if config.get("texel_format") == "rgba32_float" else 1
            target = entry["target_texture"]
            width, height = target["width"] * texel_words, target["height"]
            assert config["global_size"][2] == 1 and width * height == config["words"], (kernel, config, target)
            fragment = self.spirv(bundle / f"kernels/kernel_{kernel_id}.hlsl", "frag")
            named = [dispatcher for dispatcher, value in dispatchers.items() if value == kernel_id]
            assert named, (name, kernel)
            lines += [
                " ".join(
                    str(value)
                    for value in (
                        "library",
                        dispatcher,
                        fragment,
                        config["words"],
                        width,
                        height,
                        texel_words,
                        max(config.get("input_words", [0]) or [0]),
                        output_,
                        ",".join(str(inputs[slot]) for slot in range(len(inputs))) or "-",
                        ",".join(str(scalars.get(word, "_")) for word in range(payload)) or "-",
                    )
                )
                for dispatcher in named
            ]
        return lines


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
