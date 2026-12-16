"""Compile one SDK Host for Native and Unity and check atomic republication."""

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.native_aot import NativeAOT, SUFFIX  # noqa: E402


def main():
    build, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    native = NativeAOT(build, 180)
    with tempfile.TemporaryDirectory(prefix="native-sdk-", dir=output) as scratch:
        root = Path(scratch).resolve()
        consumer = root / "build"
        (root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(native_sdk_consumer LANGUAGES NONE)\n"
            "find_package(UdonCL 0.1 CONFIG REQUIRED)\n"
            "udoncl_add_host_library(app host.c)\n"
            "udoncl_add_native_library(example-native HOST_LIBRARIES app NATIVE_MODE all)\n"
            "udoncl_add_unity_library(example-unity HOST_LIBRARIES app)\n",
            encoding="utf-8",
        )
        host = root / "host.c"
        host.write_text(
            '#include <udoncl/export.h>\n'
            'UDONCL_PROGRAM("native_sdk_consumer");\n'
            'UDONCL_EXPORT int answer(void) { return 42; }\n',
            encoding="utf-8",
        )
        main_source = root / "main.c"
        main_source.write_text(
            '#include "Device.h"\n'
            'int __vrc_native_host_initialize(void);\n'
            'int answer(void);\n'
            'int main(int argc, char **argv) {\n'
            '  if (argc != 2 || udonclNativeDeviceOpen(argv[1])) return 2;\n'
            '  int status = __vrc_native_host_initialize() || answer() != 42;\n'
            '  udonclNativeDeviceClose();\n'
            '  return status;\n'
            '}\n',
            encoding="utf-8",
        )
        native.configure(root, consumer)
        artifact = native.build_target(consumer, "example-native")
        unity = native.build_target(consumer, "example-unity")
        assert (unity / "host.uasm").is_file()
        assert (unity / "display.shader").is_file()
        original = {}
        for mode in ("sync", "async", "scheduled"):
            variant = artifact / mode
            manifest = variant / "manifest.json"
            original[manifest] = manifest.read_bytes()
            assert json.loads(original[manifest])["native_mode"] == mode
            assert (variant / "host.bc").is_file()
            executable = native.link(variant, main_source, root / f"{mode}{SUFFIX}")
            native.run([executable, variant])

        # The source compiles, but the artifact compiler cannot recover this
        # public Host body. The previously published modes must remain usable.
        host.write_text(
            '#include <udoncl/export.h>\n'
            'UDONCL_PROGRAM("native_sdk_consumer");\n'
            'extern int missing_import(void);\n'
            'UDONCL_EXPORT int answer(void) { return missing_import(); }\n',
            encoding="utf-8",
        )
        try:
            native.build_target(consumer, "example-native")
        except RuntimeError as error:
            assert "missing_import" in str(error), error
        else:
            raise AssertionError("the invalid Host was published")
        for manifest, previous in original.items():
            assert manifest.read_bytes() == previous
            mode = manifest.parent.name
            native.run([root / f"{mode}{SUFFIX}", manifest.parent])


if __name__ == "__main__":
    main()
