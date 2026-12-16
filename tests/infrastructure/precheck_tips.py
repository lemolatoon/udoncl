from contextlib import closing, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "scripts"))

import precheck_hooks  # noqa: E402
import precheck_service  # noqa: E402
from precheck_service import (  # noqa: E402
    ValidationDatabase,
    claim_ready_job,
    coordinator,
    status_main,
)


ZERO_OID = "0" * 40


def check_git_console():
    flag = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    result = subprocess.CompletedProcess([], 0, stdout="refs/heads/main\n")
    with (
        patch.object(precheck_service, "os", SimpleNamespace(name="nt")),
        patch.object(subprocess, "CREATE_NO_WINDOW", flag, create=True),
        patch.object(subprocess, "run", return_value=result) as invoked,
    ):
        assert precheck_service.git(ROOT, "for-each-ref") == "refs/heads/main"
        assert invoked.call_args.kwargs.get("creationflags", 0) & flag, (
            "Git can open a console"
        )
        assert precheck_service.head_branch(ROOT) == "refs/heads/main"
        assert invoked.call_args.kwargs.get("creationflags", 0) & flag
    with (
        patch.object(precheck_service, "os", SimpleNamespace(name="posix")),
        patch.object(subprocess, "run", return_value=result) as invoked,
    ):
        precheck_service.git(ROOT, "for-each-ref")
        assert "creationflags" not in invoked.call_args.kwargs


def git(repository, *args):
    return subprocess.run(
        ["git", *args],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def init(repository):
    repository.mkdir()
    git(repository, "init", "-b", "main")
    git(repository, "config", "user.email", "precheck@example.invalid")
    git(repository, "config", "user.name", "Precheck Test")
    git(repository, "config", "core.hooksPath", ".git/hooks")


def commit(repository, message):
    git(repository, "commit", "--allow-empty", "-m", message)
    return git(repository, "rev-parse", "HEAD")


def state(database, sha):
    row = database.connection.execute(
        "SELECT state, attempt, error_summary FROM jobs WHERE commit_sha=?", (sha,)
    ).fetchone()
    return tuple(row) if row else None


def run_command(command):
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        try:
            command()
        except SystemExit as error:
            return error.code, output.getvalue()
    return 0, output.getvalue()


def status(repository, cache, *arguments):
    return run_command(
        lambda: status_main(
            ["--repo", str(repository), "--cache-root", str(cache), *arguments]
        )
    )


def push(repository, cache, *updates, remote="origin"):
    with (
        patch("sys.stdin", io.StringIO("\n".join(updates))),
        patch.object(precheck_hooks, "default_cache_root", return_value=cache),
    ):
        return run_command(lambda: precheck_hooks.pre_push(repository, remote))


def check_push(repository, cache):
    init(repository)
    anchor = commit(repository, "anchor")
    (repository / ".precheck-baseline").write_text(anchor + "\n", encoding="utf-8")
    git(repository, "add", ".precheck-baseline")
    parent = commit(repository, "failed parent")
    tip = commit(repository, "passed tip")
    fresh = commit(repository, "missing tip")
    git(repository, "branch", "topic", fresh)
    git(repository, "update-ref", "refs/remotes/origin/main", anchor)
    git(repository, "config", "remote.origin.url", ".")
    git(repository, "config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*")
    git(repository, "config", "branch.main.remote", "origin")
    git(repository, "config", "branch.main.merge", "refs/heads/main")
    git(repository, "reset", "--hard", tip)

    with closing(ValidationDatabase(cache / "queue.sqlite3")) as database:
        for sha, result in ((parent, "failed"), (tip, "passed")):
            database.enqueue(repository, sha)
            token = f"worker-{result}"
            assert database.claim(0, token) == sha
            database.finish(sha, token, {"state": result}, [])

        main_update = f"refs/heads/main {tip} refs/heads/main {'a' * 40}"
        topic_update = f"refs/heads/topic {fresh} refs/heads/topic {ZERO_OID}"
        rewind = f"refs/heads/main {parent} refs/heads/main {tip}"
        deletion = f"(delete) {ZERO_OID} refs/heads/deleted {fresh}"
        with (
            patch.object(precheck_hooks, "result_fingerprint_matches", return_value=True),
            patch("precheck_service.result_fingerprint_matches", return_value=True),
        ):
            code, output = push(repository, cache, main_update, deletion)
            assert code == 0, output
            code, output = status(repository, cache, "--outgoing", "--failures", "--unreported")
            assert code == 0 and parent not in output, output
            code, output = status(repository, cache, "--outgoing", "--wait", "--require-passed")
            assert code == 0 and tip in output and parent not in output, output

            git(repository, "update-ref", "refs/remotes/origin/main", tip)
            code, output = status(
                repository, cache, "--outgoing", "--wait", "--require-passed"
            )
            assert code == 0 and not output, (code, output)
            git(repository, "update-ref", "refs/remotes/origin/main", fresh)
            code, output = status(
                repository, cache, "--outgoing", "--wait", "--require-passed"
            )
            assert code == 0 and not output, (code, output)
            code, output = push(repository, cache, main_update, topic_update)
            assert code == 1 and fresh in output and parent not in output, output
            assert state(database, fresh)[0] == "queued"
            code, output = push(repository, cache, rewind)
            assert code == 1 and parent in output, output
            assert push(repository, cache, f"anchor {anchor} refs/heads/anchor {ZERO_OID}")[0] == 0

            # Git sends the tag object ID for an annotated tag push.
            git(repository, "tag", "-a", "release", "-m", "release", tip)
            tag = git(repository, "rev-parse", "refs/tags/release")
            assert push(repository, cache, f"refs/tags/release {tag} refs/tags/release {ZERO_OID}")[0] == 0

        with patch.object(
            precheck_hooks, "result_fingerprint_matches", return_value=False
        ):
            code, output = push(repository, cache, main_update)
            assert code == 1 and "state=stale" in output, output
            assert state(database, tip)[0] == "queued"


def check_queue(repository, cache, order):
    init(repository)
    old = commit(repository, "obsolete before startup")
    main = commit(repository, "latest main")
    git(repository, "branch", "scratch", old)
    git(repository, "branch", "topic", old)
    git(repository, "switch", "topic")
    first_topic = commit(repository, "previous topic")
    with patch.object(precheck_hooks, "default_cache_root", return_value=cache):
        precheck_hooks.post_commit(repository)
        topic = commit(repository, "latest topic")
        precheck_hooks.post_commit(repository)
    git(repository, "switch", "main")

    with closing(ValidationDatabase(cache / "queue.sqlite3")) as database:
        database.enqueue(repository, old)
        database.enqueue(repository, main)
        database.set_queue_order(order)
        database.set_worker_count(0)
        coordinator(repository, cache, 1, True)
        for sha in (old, first_topic):
            row = state(database, sha)
            assert row[:2] == ("cancelled", 0) and "superseded" in row[2], row
        for sha in (main, topic):
            assert state(database, sha)[:2] == ("queued", 0)
        code, output = status(
            repository, cache, "--commit", old, "--wait", "--require-passed"
        )
        assert code != 0 and "superseded" in output, (code, output)

        git(repository, "reset", "--hard", old)
        git(repository, "worktree", "add", "--detach", str(cache / "detached"), main)
        token = "claim"
        claimed = claim_ready_job(database, repository, cache, 0, token)[0]
        assert claimed in {old, topic}, claimed
        assert state(database, main)[:2] == ("cancelled", 0)
        assert state(database, old)[0] in {"queued", "running"}
        database.finish(claimed, token, {"state": "passed"}, [])

        # Obsolescence is based on current refs, including branch rewrites.
        rewrite = commit(repository, "replacement for main")
        with patch.object(precheck_hooks, "default_cache_root", return_value=cache):
            precheck_hooks.post_commit(repository)
        claimed = claim_ready_job(database, repository, cache, 0, "second")[0]
        assert claimed in {rewrite, topic}, claimed
        assert state(database, old)[0] in {"passed", "cancelled"}
        assert state(database, first_topic)[0] == "cancelled"


def check_explicit_push(repository, cache):
    init(repository)
    anchor = commit(repository, "anchor")
    (repository / ".precheck-baseline").write_text(anchor + "\n", encoding="utf-8")
    git(repository, "add", ".precheck-baseline")
    first_request = commit(repository, "raw push one")
    second_request = commit(repository, "raw push two")
    other_remote = commit(repository, "independent raw push")
    commit(repository, "main tip")

    def request(sha, remote):
        code, output = push(
            repository, cache, f"{sha} {sha} refs/heads/review {ZERO_OID}", remote=remote
        )
        assert code == 1 and sha in output, output

    request(first_request, "origin")
    request(other_remote, "review-remote")
    request(second_request, "origin")
    with closing(ValidationDatabase(cache / "queue.sqlite3")) as database:
        database.set_worker_count(0)
        coordinator(repository, cache, 1, True)
        assert state(database, first_request)[:2] == ("cancelled", 0)
        for sha in (second_request, other_remote):
            assert state(database, sha)[:2] == ("queued", 0)
        deletion = f"(delete) {ZERO_OID} refs/heads/review {other_remote}"
        assert push(repository, cache, deletion, remote="review-remote")[0] == 0
        assert claim_ready_job(database, repository, cache, 0, "raw")[0] == second_request
        assert state(database, other_remote)[:2] == ("cancelled", 0)


def check_idle_refresh(repository, cache):
    init(repository)
    old = commit(repository, "old tip")
    latest = commit(repository, "new tip")
    with closing(ValidationDatabase(cache / "queue.sqlite3")) as database:
        database.enqueue(repository, old)
        database.enqueue(repository, latest)
        with (
            patch.object(precheck_service.time, "monotonic", return_value=123.0),
            patch.object(precheck_service, "git", wraps=precheck_service.git) as refs,
        ):
            database.sync_tip_queue(repository)
            assert state(database, old)[0] == "cancelled"
            assert state(database, latest)[0] == "queued"
            database.sync_tip_queue(repository)
            assert refs.call_count == 1, "idle reconciliation reopened Git for a valid queued tip"
            git(repository, "reset", "--hard", old)
            assert database.claim(0, "worker", root=repository) == old
            assert refs.call_count == 2, "claim must read current refs before starting work"
            assert state(database, latest)[0] == "cancelled"


checks = []
with tempfile.TemporaryDirectory(prefix="udoncl precheck tips ") as temporary:
    sandbox = Path(temporary)
    for name, check in (
        ("push", check_push),
        ("explicit push", check_explicit_push),
        ("idle refresh", check_idle_refresh),
        ("fifo", lambda repo, cache: check_queue(repo, cache, "fifo")),
        ("lifo", lambda repo, cache: check_queue(repo, cache, "lifo")),
    ):
        try:
            check(sandbox / f"{name}-repo", sandbox / f"{name}-cache")
        except AssertionError as error:
            checks.append(f"{name}: {error}")
    assert not checks, "\n".join(checks)

check_git_console()
print("precheck_tips=passed")
