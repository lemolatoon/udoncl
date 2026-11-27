"""The Unity gate's cleanup and failure reporting, run against a fake Editor.

The Editor and the processes it starts can keep files under
Assets/udoncl-generated open for a moment after the gate stops it. The gate
must stop the whole process tree, retry the removal, and report a removal that
never succeeds as a cleanup failure that names the locked path, without losing
the passing test result. A test job that never starts is reported as a harness
failure, not as failing tests.
"""

import contextlib
import io
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import types


ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

import precommit  # noqa: E402
import tinyllama_gates  # noqa: E402


PASSED = {
    "data": {
        "status": "succeeded",
        "result": {
            "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
            "results": [{"fullName": "T.Gate", "state": "Passed"}],
        },
    }
}

FAKE_UNITY = textwrap.dedent(
    """\
    import os
    from pathlib import Path
    import subprocess
    import sys
    import time

    arguments = sys.argv[1:]
    project = Path(arguments[arguments.index("-projectPath") + 1])
    state = Path(os.environ["UDONCL_FAKE_UNITY_STATE"])
    (state / f"pid-unity-{os.getpid()}").write_text(str(os.getpid()))
    if os.environ.get("UDONCL_FAKE_UNITY_HOLD") == "1":
        # A process the Editor started (a shader compiler or an import
        # worker) that keeps a generated file open.
        subprocess.Popen([
            sys.executable,
            str(Path(__file__).with_name("holder.py")),
            str(project / "Assets/udoncl-generated/locked.bin"),
            str(state),
        ])
    time.sleep(600)
    """
)
HOLDER = textwrap.dedent(
    """\
    import os
    from pathlib import Path
    import sys
    import time

    handle = open(sys.argv[1], "wb")
    state = Path(sys.argv[2])
    (state / f"pid-holder-{os.getpid()}").write_text(str(os.getpid()))
    (state / "ready").write_text("1")
    time.sleep(600)
    """
)


class FakeClient:
    def __init__(self, *_args, **_kwargs):
        pass

    def initialize(self):
        pass

    def resource(self, _uri):
        return {"instances": [{"id": "fake"}]}

    def tool(self, _name, _arguments, timeout=120):
        return {"data": {"messages": []}}

    def close(self):
        pass


MISSING = object()


@contextlib.contextmanager
def patched(target, **replacements):
    saved = {name: getattr(target, name, MISSING) for name in replacements}
    for name, value in replacements.items():
        setattr(target, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is MISSING:
                delattr(target, name)
            else:
                setattr(target, name, value)


def fake_unity(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "fake_unity.py").write_text(FAKE_UNITY, encoding="utf-8")
    (directory / "holder.py").write_text(HOLDER, encoding="utf-8")
    if os.name == "nt":
        launcher = directory / "Unity.bat"
        # The short delay keeps the real Editor's order: the gate owns the
        # Editor before the Editor starts its own processes.
        launcher.write_text(
            "@ping -n 2 127.0.0.1 >nul\r\n"
            f'@"{sys.executable}" "{directory / "fake_unity.py"}" %*\r\n',
            encoding="utf-8",
        )
    else:
        launcher = directory / "Unity"
        launcher.write_text(
            f"#!{sys.executable}\n" + FAKE_UNITY, encoding="utf-8"
        )
        launcher.chmod(0o755)
    return launcher


def make_project(directory: Path) -> Path:
    project = directory / "project"
    (project / "Packages").mkdir(parents=True)
    (project / "Packages/manifest.json").write_text(
        '{"dependencies": {}}\n', encoding="utf-8"
    )
    model = project / "Assets/udoncl-generated/model"
    model.mkdir(parents=True)
    (model / "weights.bin").write_bytes(b"w" * 64)
    (model / "readonly.bin").write_bytes(b"r" * 8)
    (model / "readonly.bin").chmod(stat.S_IREAD)
    (project / "Assets/udoncl-generated.meta").write_text("guid: 1\n", encoding="utf-8")
    (project / "Assets/SerializedUdonPrograms").mkdir()
    (project / "Assets/SerializedUdonPrograms/a.asset").write_text("a\n", encoding="utf-8")
    return project


def wait_for_file(path: Path, timeout=60):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"fake Unity never created {path}")
        time.sleep(0.1)


def run_gate(
    unity: Path,
    project: Path,
    output: Path,
    ready: Path | None = None,
    test_jobs=None,
):
    def wait_for_status(_status_dir, _process, timeout=600):
        if ready is not None:
            wait_for_file(ready)
        return {"unity_port": 1}

    jobs = list(test_jobs or [PASSED])
    retries = {}
    if test_jobs is not None:
        retries = {
            "wait_for_instance_reconnect": lambda *_args, **_kwargs: None,
            "time": types.SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None),
        }
    stdout = io.StringIO()
    with patched(precommit, **retries), patched(
        precommit,
        require_unity_mcp=lambda _project: None,
        require_resolved_unity_mcp=lambda _project: None,
        wait_for_status=wait_for_status,
        McpClient=FakeClient,
        wait_for_editor=lambda *_args, **_kwargs: None,
        execute_menu_after_reload=lambda *_args, **_kwargs: None,
        start_unity_tests=lambda *_args, **_kwargs: {"data": {"job_id": "job"}},
        wait_for_test_job=lambda *_args, **_kwargs: jobs.pop(0) if len(jobs) > 1 else jobs[0],
    ), patched(shutil, which=lambda name: name), contextlib.redirect_stdout(stdout):
        try:
            precommit.run_unity_mcp_gate(
                ROOT,
                unity,
                project,
                output / "build",
                output,
                test_names=("T.Gate",),
                test_assemblies=("T",),
                prepare_standard_fixtures=False,
            )
        except BaseException as error:
            error.gate_stdout = stdout.getvalue()
            raise
    return stdout.getvalue()


def plain(path) -> str:
    return os.path.normcase(str(Path(str(path).removeprefix("\\\\?\\")).resolve()))


def refusing_rmtree(root: Path, refusals: list[int]):
    """shutil.rmtree that cannot remove root while refusals[0] > 0."""
    real_rmtree = shutil.rmtree
    locked = root / "model" / "weights.bin"

    def locked_unlink(path, *_args, **_kwargs):
        raise PermissionError(13, "simulated sharing violation", str(path))

    def rmtree(path, ignore_errors=False, onerror=None, *, onexc=None, dir_fd=None):
        if plain(path) == plain(root) and refusals[0] > 0:
            refusals[0] -= 1
            error = PermissionError(13, "simulated sharing violation", str(locked))
            if ignore_errors:
                return
            if onexc is not None:
                onexc(locked_unlink, str(locked), error)
                return
            if onerror is not None:
                onerror(locked_unlink, str(locked), (type(error), error, None))
                return
            raise error
        return real_rmtree(path, ignore_errors, onerror, onexc=onexc, dir_fd=dir_fd)

    return rmtree


def windows_process_alive(pid: int) -> bool:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) != 0
    finally:
        kernel32.CloseHandle(handle)


def kill_fakes(state: Path):
    for pid_file in state.glob("pid-*"):
        pid = int(pid_file.read_text())
        if os.name == "nt":
            if not windows_process_alive(pid):
                continue
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            with contextlib.suppress(OSError):
                os.kill(pid, 9)


def remove_temporary(path: Path):
    def clear_read_only(function, failing, _error):
        os.chmod(failing, stat.S_IWRITE)
        function(failing)

    for _ in range(50):
        with contextlib.suppress(OSError):
            shutil.rmtree(path, onexc=clear_read_only)
        if not path.exists():
            return
        time.sleep(0.2)


def scenario(name: str):
    directory = Path(tempfile.mkdtemp(prefix=f"udoncl-lifecycle-{name}-"))
    state = directory / "state"
    state.mkdir()
    os.environ["UDONCL_FAKE_UNITY_STATE"] = str(state)
    return directory, state


def generated_snapshot(project: Path):
    return precommit.tree_snapshot(project / "Assets/udoncl-generated")


# A removal that fails while the Editor's files are still locked is retried,
# and the gate then restores the backup and passes.
directory, state = scenario("transient")
try:
    os.environ["UDONCL_FAKE_UNITY_HOLD"] = "0"
    project = make_project(directory)
    before = generated_snapshot(project)
    refusals = [2]
    generated = project / "Assets/udoncl-generated"
    with patched(shutil, rmtree=refusing_rmtree(generated, refusals)):
        stdout = run_gate(fake_unity(directory / "unity"), project, directory / "out")
    assert refusals == [0], refusals
    assert "unity_mcp_tests=passed tests=1 cleanup=passed" in stdout, stdout
    assert generated_snapshot(project) == before
    assert not (directory / "out/unity-lifecycle-backup").exists()
finally:
    kill_fakes(state)
    remove_temporary(directory)

# A removal that never succeeds is a cleanup failure: it names the locked path,
# keeps the passing test count and the backup, and still restores the rest of
# the project.
directory, state = scenario("locked")
try:
    os.environ["UDONCL_FAKE_UNITY_HOLD"] = "0"
    project = make_project(directory)
    manifest = (project / "Packages/manifest.json").read_bytes()
    generated = project / "Assets/udoncl-generated"
    refusals = [10**9]
    try:
        with patched(
            precommit, LIFECYCLE_REMOVE_DELAYS=(0.01, 0.01)
        ), patched(shutil, rmtree=refusing_rmtree(generated, refusals)):
            run_gate(fake_unity(directory / "unity"), project, directory / "out")
    except precommit.UnityCleanupError as error:
        message = str(error)
        stdout = error.gate_stdout
    else:
        raise AssertionError("a locked lifecycle directory passed the gate")
    assert str(generated) in message and "weights.bin" in message, message
    assert "simulated sharing violation" in message, message
    assert "unity_mcp_tests=passed tests=1 cleanup=failed" in stdout, stdout
    assert "cleanup=passed" not in stdout, stdout
    backup = directory / "out/unity-lifecycle-backup/udoncl-generated"
    assert (backup / "model/weights.bin").is_file()
    assert (project / "Packages/manifest.json").read_bytes() == manifest
finally:
    kill_fakes(state)
    remove_temporary(directory)

# A process the Editor started keeps a generated file open after the Editor is
# stopped. Windows refuses to delete an open file, so the gate must stop the
# whole Editor process tree before it restores the backup.
if os.name == "nt":
    directory, state = scenario("held")
    try:
        os.environ["UDONCL_FAKE_UNITY_HOLD"] = "1"
        project = make_project(directory)
        before = generated_snapshot(project)
        stdout = run_gate(
            fake_unity(directory / "unity"),
            project,
            directory / "out",
            ready=state / "ready",
        )
        assert "unity_mcp_tests=passed tests=1 cleanup=passed" in stdout, stdout
        assert generated_snapshot(project) == before
        pids = sorted(pid_file.name for pid_file in state.glob("pid-*"))
        assert len(pids) == 2 and pids[0].startswith("pid-holder-"), pids
        for pid_file in state.glob("pid-*"):
            pid = int(pid_file.read_text())
            assert not windows_process_alive(pid), f"{pid_file.name} outlived the gate"
    finally:
        kill_fakes(state)
        remove_temporary(directory)

# A test job that never starts in any in-session attempt is a harness failure:
# it is reported as such, and the gate script retries the session, instead of
# reporting failing tests.
NOT_STARTED = {
    "data": {
        "status": "failed",
        "result": None,
        "progress": {"completed": 0, "total": None},
        "error": "Test job failed to initialize (tests did not start within timeout)",
    }
}
directory, state = scenario("not-started")
try:
    os.environ["UDONCL_FAKE_UNITY_HOLD"] = "0"
    project = make_project(directory)
    try:
        run_gate(
            fake_unity(directory / "unity"),
            project,
            directory / "out",
            test_jobs=[NOT_STARTED] * 4,
        )
    except RuntimeError as error:
        message = f"{type(error).__name__}: {error}"
        stdout = error.gate_stdout
    else:
        raise AssertionError("a test job that never started passed the gate")
    assert stdout.count("unity_mcp_tests=retry reason=transient_test_start_timeout") == 3, stdout
    assert "never started" in message and "4 attempts" in message, message
    assert "tests did not start within timeout" in message, message
    assert tinyllama_gates.is_transient_failure(
        f"Traceback (most recent call last):\n{message}\n"
    ), message
    assert (directory / "out/unity-mcp-results-attempt-4.json").is_file()
finally:
    kill_fakes(state)
    remove_temporary(directory)

print("precommit_lifecycle_cleanup=passed")
