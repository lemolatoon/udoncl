"""Verify Unity Device fixtures can be found with a detached staged package."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

from package_example_artifacts import staged_package_path
import unity_ci


def main():
    with TemporaryDirectory() as temporary:
        base = Path(temporary).resolve()
        source = base / "source"
        build = base / "compiler-build"
        output = base / "runner-output"
        staged = staged_package_path(build)
        bundles = {
            "udonblas": "unity-bundle",
            "udondnn": "unity-softmax-bundle",
        }
        host_bundle = build / "tests/host-semantics/artifact-generated/bundle"

        def run(command, **_kwargs):
            if command[0] == "ctest":
                assert command[command.index("-R") + 1] == "^host-semantics-artifact$"
                assert Path(command[command.index("--test-dir") + 1]) == build
                host_bundle.mkdir(parents=True)
                (host_bundle / "manifest.json").write_text("{}", encoding="utf-8")
                (build / "tests/host-semantics/artifact-path.txt").write_text(
                    str(host_bundle), encoding="utf-8"
                )
                return
            tool = Path(command[0]).name
            if tool == "udoncl-opt":
                assembly = Path(command[command.index("-o") + 1])
                fixture = Path(command[command.index("-o") - 1])
                assert fixture.parent == source / "tests/unity/Inputs"
                assert (ROOT / fixture.relative_to(source)).is_file()
                assembly.write_text(fixture.name, encoding="utf-8")
                return
            if tool == "udoncl-translate":
                assembly = Path(command[2])
                output_file = Path(command[command.index("-o") + 1])
                output_file.write_text(
                    assembly.read_text(encoding="utf-8"), encoding="utf-8"
                )
                return
            script = Path(command[1])
            if script.name == "run_device.py":
                library = script.parent.name
                fixture_output = Path(command[command.index("--output") + 1])
                bundle = fixture_output / bundles[library]
                bundle.mkdir(parents=True)
                (bundle / "manifest.json").write_text("{}", encoding="utf-8")

        with patch.object(unity_ci, "run", run), patch.object(
            unity_ci, "executable", lambda path: path
        ):
            environment = unity_ci.prepare_fixtures(source, build, output)

        assert isinstance(environment, dict), (
            "The Unity Editor needs an explicit fixture environment when "
            f"it imports the package from {staged}, got {environment!r}"
        )
        device_root = Path(environment["UDONCL_DEVICE_FIXTURE_ROOT"])
        assert Path(environment["UDONCL_HOST_SEMANTICS_BUNDLE"]) == host_bundle
        scalar = Path(environment["UDONCL_LOWERED_UASM"])
        continuation = Path(environment["UDONCL_CONTINUATION_UASM"])
        assert scalar.read_text(encoding="utf-8") == "scalar.mlir"
        assert continuation.read_text(encoding="utf-8") == "continuation.mlir"
        # The NUnit setup loads the transfer fixture beside the continuation.
        async_buffer = continuation.with_name("async-buffer.uasm")
        assert async_buffer.is_file(), f"Unity will not find {async_buffer}"
        assert async_buffer.read_text(encoding="utf-8") == "async-buffer.mlir"
        assert device_root.parent == output, device_root
        for library, bundle in bundles.items():
            assert (device_root / f"{library}-device-run" / bundle / "manifest.json").is_file()
        assert not (source / "build").exists(), "gate left fixtures in the source checkout"
        assert not device_root.is_relative_to(staged)


if __name__ == "__main__":
    main()
