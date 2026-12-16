"""Exercise required Triton configuration for exact commit snapshots."""

from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import call, patch


ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "scripts"))

import precommit
from precheck_triton import prepare_triton_sdk


def check_snapshot_configuration(directory):
    checkout = directory / "checkout"
    build = directory / "build"
    triton = directory / "sdk"
    reference_options = ["-DUDONCL_ENABLE_NATIVE_ONNX_TESTS=ON",
                         "-DUDONCL_TRITON_PYTHON_EXECUTABLE=python"]
    with (
        patch.object(precommit, "prepare_triton_sdk", return_value=triton) as prepare,
        patch.object(precommit, "prepare_native_reference_tests",
                     return_value=(reference_options, True, True)) as references,
        patch.object(precommit, "run") as run,
    ):
        precommit.configure_commit_snapshot(checkout, build)
    configure = run.call_args_list[0].args[0]
    assert "-DUDONCL_ENABLE_TRITON=ON" in configure, configure
    assert f"-DUDONCL_TRITON_ROOT={triton}" in configure, configure
    assert all(option in configure for option in reference_options), configure
    prepare.assert_called_once_with(checkout, build)
    references.assert_called_once_with(checkout, build)
    assert run.call_args_list[1:] == [
        call(
            [sys.executable, checkout / "tests/infrastructure/triton/check_ctest_coverage.py", build,
             "--native-fragment", "--python-frontend"],
            cwd=checkout,
        ),
        call(
            [sys.executable, checkout / "tests/native/check_reference_ctest.py", build, "--triton"],
            cwd=checkout,
        )
    ], run.call_args_list


def checkout(directory, llvm_build):
    for relative in ("scripts/install_triton.py", "cmake/triton-lock.json", ".deps/llvm23/receipt"):
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(llvm_build, encoding="utf-8")
    return directory


def check_snapshot_cache(directory):
    first = checkout(directory / "worker1", "llvm-build-one")
    second = checkout(directory / "worker2", "llvm-build-one")
    third = checkout(directory / "worker3", "llvm-build-two")
    first_build = directory / "build1"
    second_build = directory / "build2"
    third_build = directory / "build3"
    cache = directory / "cache"
    def expected_receipt(llvm):
        return {"llvm": (llvm / "receipt").read_text(encoding="utf-8")}

    installer = SimpleNamespace(expected_receipt=expected_receipt)

    def fake_install(args, *, cwd, check):
        prefix = args[args.index("--prefix") + 1]
        assert args[1] == cwd / "scripts/install_triton.py" and check
        assert args[args.index("--llvm-root") + 1] == cwd / ".deps/llvm23"
        if "--check" in args:
            assert prefix.is_dir(), prefix
        else:
            prefix.mkdir()

    with (
        patch.dict(sys.modules, {"install_triton": installer}),
        patch("precheck_triton.default_cache_root", return_value=cache),
        patch("precheck_triton.subprocess.run", side_effect=fake_install) as run,
    ):
        shared = prepare_triton_sdk(first, first_build)
        assert prepare_triton_sdk(second, second_build) == shared
        alternate = prepare_triton_sdk(third, third_build)
        assert alternate != shared
        assert all(prefix.parent == cache / "triton-sdk" for prefix in (shared, alternate))
        commands = [invocation.args[0] for invocation in run.call_args_list]
        assert ["--check" in cmd for cmd in commands] == [False, True, True, False, True]
        for command, private_build in ((commands[0], first_build), (commands[3], third_build)):
            for flag in ("--source-dir", "--build-dir"):
                assert private_build in command[command.index(flag) + 1].parents
        assert not second_build.exists()

        run.reset_mock(side_effect=True)
        run.side_effect = subprocess.CalledProcessError(1, "checked Triton SDK")
        try:
            prepare_triton_sdk(first, first_build)
        except subprocess.CalledProcessError:
            assert run.call_count == 1 and "--check" in run.call_args.args[0]
        else:
            raise AssertionError("a rejected cached SDK was accepted")

        run.reset_mock()
        try:
            prepare_triton_sdk(directory / "incomplete", first_build)
        except RuntimeError as error:
            assert "requires the pinned Triton SDK installer and lock" in str(error)
            run.assert_not_called()
        else:
            raise AssertionError("a snapshot without a Triton lock was accepted")


with tempfile.TemporaryDirectory() as temporary:
    directory = Path(temporary)
    check_snapshot_configuration(directory)
    check_snapshot_cache(directory)
