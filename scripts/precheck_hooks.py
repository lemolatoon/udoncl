#!/usr/bin/env python3
"""Tracked Git hook entry points for commit validation."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from precheck_service import (
    ValidationDatabase,
    default_cache_root,
    head_branch,
    push_updates,
    repository_root,
    require_ready,
    result_fingerprint_matches,
    SUPERSEDED_JOB,
)


def pre_commit(root: Path):
    cache_root = default_cache_root(root)
    require_ready(root, cache_root)
    subprocess.run(
        [sys.executable, root / "scripts/format.py", "--check"],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "diff", "--cached", "--check"], cwd=root, check=True)


def post_commit(root: Path):
    cache_root = default_cache_root(root)
    database = ValidationDatabase(cache_root / "queue.sqlite3")
    commit, inserted = database.enqueue(root, "HEAD", branch=head_branch(root))
    database.close()
    print(f"precheck_enqueued={commit} new={str(inserted).lower()}")


def pre_push(root: Path, remote_name: str | None):
    try:
        updates = push_updates(root, sys.stdin.read().splitlines())
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not updates:
        return
    cache_root = default_cache_root(root)
    database = ValidationDatabase(cache_root / "queue.sqlite3")
    missing = []
    blocked = []
    checked = {}
    for update in updates:
        commit = update.commit
        if commit and commit not in checked:
            row = database.connection.execute(
                "SELECT * FROM jobs WHERE commit_sha=?", (commit,)
            ).fetchone()
            passed = (
                row is not None
                and row["state"] == "passed"
                and result_fingerprint_matches(root, cache_root, commit, row)
            )
            checked[commit] = (row, passed)
        row, passed = checked[commit] if commit else (None, False)
        database.record_push_tip(remote_name or "", update, needs_validation=not passed)
        if not commit or passed:
            continue
        if row is None:
            if commit not in missing:
                missing.append(commit)
                database.enqueue(root, commit)
        else:
            state = row["state"] if row["state"] != "passed" else "stale"
            record = (commit, state, row["error_summary"])
            if record not in blocked:
                blocked.append(record)
                if state == "stale" or (
                    state == "cancelled" and row["error_summary"] == SUPERSEDED_JOB
                ):
                    database.retry(commit, previous_state=row["state"])
    database.close()
    for commit in missing:
        print(f"unvalidated outgoing tip: {commit}", file=sys.stderr)
    for commit, state, error in blocked:
        print(
            f"outgoing tip is not validated: {commit} state={state}"
            + (f" error={error}" if error else ""),
            file=sys.stderr,
        )
    if missing or blocked:
        print(
            "wait for the requested tip with: python scripts/precheck_status.py "
            "--commit <sha> --wait --require-passed",
            file=sys.stderr,
        )
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hook", choices=("pre-commit", "post-commit", "pre-push"))
    parser.add_argument("--remote-name")
    args = parser.parse_args()
    root = repository_root()
    if args.hook == "pre-commit":
        pre_commit(root)
    elif args.hook == "post-commit":
        post_commit(root)
    else:
        pre_push(root, args.remote_name)


if __name__ == "__main__":
    main()
