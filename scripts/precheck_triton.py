"""Provide a verified, shared Triton SDK to isolated commit snapshot builds."""

import contextlib
import errno
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from precheck_service import CoordinatorLock, default_cache_root


def prepare_triton_sdk(root: Path, build: Path) -> Path:
    """Check a published SDK, or build it using this worker's private paths."""
    llvm = root / ".deps/llvm23"
    installer = root / "scripts/install_triton.py"
    if not installer.is_file() or not (root / "cmake/triton-lock.json").is_file():
        raise RuntimeError("commit validation requires the pinned Triton SDK installer and lock")

    from install_triton import expected_receipt

    receipt = json.dumps(expected_receipt(llvm), sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(receipt.encode("utf-8")).hexdigest()[:24]
    prefix = default_cache_root(root) / "triton-sdk" / key
    command = [sys.executable, installer, "--llvm-root", llvm, "--prefix", prefix]
    if not prefix.exists():
        with contextlib.ExitStack() as lock:
            while True:
                try:
                    lock.enter_context(CoordinatorLock(prefix.with_suffix(".lock")))
                    break
                except RuntimeError as error:
                    if (
                        not isinstance(error.__cause__, OSError)
                        or error.__cause__.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}
                    ):
                        raise
                    time.sleep(1)
            if not prefix.exists():
                # The installer publishes the checked prefix atomically. Neither
                # source nor build outputs are shared with another worker.
                workspace = build / f"tt-{key}"
                subprocess.run(
                    [
                        *command,
                        "--source-dir",
                        workspace / "src",
                        "--build-dir",
                        workspace / "build",
                    ],
                    cwd=root,
                    check=True,
                )
    subprocess.run([*command, "--check"], cwd=root, check=True)
    return prefix
