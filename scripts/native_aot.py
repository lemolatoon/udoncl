"""Build Native artifacts with the SDK and link their machine-native callers."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = sys.platform == "win32"
SUFFIX = ".exe" if WINDOWS else ""


def hardware_device(environment=None, platform=None):
    environment = os.environ if environment is None else environment
    platform = sys.platform if platform is None else platform
    device = environment.get("UDONCL_NATIVE_D3D11_DEVICE", "hardware") or "hardware"
    if platform != "win32":
        raise RuntimeError("the full SD example needs the Windows D3D11 hardware renderer")
    if device != "hardware" and not (device.startswith("hardware:") and len(device) > 9):
        raise RuntimeError(
            "the full SD example needs the hardware adapter (WARP cannot finish it). "
            "Select hardware or hardware:NAME in UDONCL_NATIVE_D3D11_DEVICE"
        )
    return device


def cmake_string(value):
    """Quote one CMake argument without expanding path or model names."""
    value = str(value).replace("\\", "/") if isinstance(value, Path) else str(value)
    delimiter = "="
    while f"]{delimiter}]" in value:
        delimiter += "="
    return f"[{delimiter}[{value}]{delimiter}]"


def read_cmake_cache(build):
    cache = {}
    for line in (Path(build) / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith(("//", "#")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cache[key.split(":", 1)[0]] = value
    return cache


class NativeAOT:
    def __init__(self, build, timeout, *, device=None):
        self.build = Path(build).resolve()
        self.timeout = timeout
        self.environment = os.environ.copy()
        if device is not None:
            self.environment["UDONCL_NATIVE_D3D11_DEVICE"] = device
        self.cache = read_cmake_cache(self.build)
        llvm = self.cache.get("LLVM_DIR")
        self.llvm = Path(llvm).parents[2] if llvm else ROOT / ".deps/llvm23"
        self.clang = self.llvm / "bin" / f"clang{SUFFIX}"

    def run(self, command, **kwargs):
        try:
            return subprocess.run(
                [str(item) for item in command], env=self.environment,
                check=True, timeout=self.timeout, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0,
                **kwargs,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{error}\n{error.stdout}") from error

    def run_logged(self, command, log_path):
        command = [str(item) for item in command]
        with open(log_path, "w", encoding="utf-8") as output:
            process = subprocess.Popen(
                command, env=self.environment, stdout=output, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0,
            )
            deadline = time.monotonic() + self.timeout
            try:
                with open(log_path, encoding="utf-8", errors="replace") as log:
                    while process.poll() is None:
                        for line in log:
                            print(line, end="", flush=True)
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, self.timeout)
                        try:
                            process.wait(timeout=min(1.0, remaining))
                        except subprocess.TimeoutExpired:
                            continue
                    for line in log:
                        print(line, end="", flush=True)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)

    def configure(self, source, build, *options):
        command = ["cmake", "-S", source, "-B", build]
        if generator := self.cache.get("CMAKE_GENERATOR"):
            command += ["-G", generator]
        if self.cache.get("CMAKE_GENERATOR") == "Ninja" and "CMAKE_MAKE_PROGRAM" in self.cache:
            command.append(f"-DCMAKE_MAKE_PROGRAM={self.cache['CMAKE_MAKE_PROGRAM']}")
        command += [
            f"-DCMAKE_PREFIX_PATH={ROOT / 'cmake'}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DUDONCLC_EXECUTABLE={self.build / f'tools/vrccl/udonclc{SUFFIX}'}",
            f"-DUDONCL_ONNX_FRONTEND_EXECUTABLE={self.build / f'tools/onnx-frontend/udoncl-onnx-frontend{SUFFIX}'}",
            f"-DUDONCL_CLANG_EXECUTABLE={self.clang}",
            f"-DUDONCL_LLVM_LINK_EXECUTABLE={self.llvm / 'bin' / f'llvm-link{SUFFIX}'}",
            *options,
        ]
        self.run(command)

    def build_target(self, build, target):
        self.run(["cmake", "--build", build, "--target", target])
        return Path(build) / "udoncl" / target / "artifact"

    def link(self, artifact, main, executable, *, includes=()):
        """Link the compiled SPIR32 Host to a native C main and the renderer."""
        artifact = Path(artifact).resolve()
        executable = Path(executable).resolve()
        manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("artifact_stage") != "native-udoncl-library":
            raise ValueError(f"not a Native artifact: {artifact}")
        if not WINDOWS and manifest["device"]["kernels"]:
            self._compile_vulkan_shaders(artifact)
        self.environment.setdefault(
            "UDONCL_NATIVE_SHADER_CACHE", str(executable.parent / "shader-cache")
        )
        runtime = self.build / "lib/Runtime/NativeHost"
        main_object = executable.with_suffix(".o")
        flags = ["-fms-runtime-lib=dll"] if WINDOWS else []
        self.run([
            self.clang, "-std=c11", "-c", main, "-o", main_object,
            f"-I{ROOT / 'lib/Runtime/NativeHost'}", f"-I{ROOT / 'include'}",
            *(f"-I{path}" for path in includes), *flags,
        ])
        if WINDOWS:
            native_library = runtime / "VRCNativeHostRuntime.lib"
            shutil.copy2(runtime / "VRCNativeHostRuntime.dll", executable.parent)
            shutil.copy2(self.llvm / "bin/mlir_async_runtime.dll", executable.parent)
            async_library = self.llvm / "lib/mlir_async_runtime.lib"
            platform_flags = flags
        else:
            native_library = runtime / "libVRCNativeHostRuntime.so"
            async_library = self.llvm / "lib/libmlir_async_runtime.so"
            platform_flags = [f"-Wl,-rpath,{runtime}", f"-Wl,-rpath,{async_library.parent}"]
        self.run([
            self.clang, "--driver-mode=g++", main_object, artifact / manifest["program"]["bitcode"],
            native_library, async_library, *platform_flags, "-o", executable,
        ])
        return executable

    def _compile_vulkan_shaders(self, artifact):
        vertex = artifact / "fullscreen.hlsl"
        vertex.write_text(
            "float4 vert(uint id : SV_VertexID) : SV_Position {\n"
            "  return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1);\n"
            "}\n", encoding="utf-8",
        )
        shaders = [(vertex, "vert")]
        shaders.extend((path, "frag") for path in sorted((artifact / "kernels").glob("*.hlsl")))
        for path, stage in shaders:
            self.run([
                "glslangValidator", "-D", "-V", "-S", stage, "-e", stage,
                "--auto-map-bindings", "--auto-map-locations", path,
                "-o", path.with_suffix(".spv"),
            ])
