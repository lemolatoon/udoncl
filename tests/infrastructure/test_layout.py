"""Check that repository test sources live in the agreed test directories."""

from pathlib import Path, PurePosixPath
import subprocess


def main():
    root = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--", "tests/"]
    )
    allowed = {"infrastructure", "lit", "native", "unity"}
    outside = []
    for entry in tracked.decode("utf-8").split("\0"):
        if not entry or entry == "tests/CMakeLists.txt":
            continue
        path = PurePosixPath(entry)
        if len(path.parts) < 3 or path.parts[1] not in allowed:
            outside.append(entry)
    if outside:
        raise SystemExit("Test sources outside the agreed directories:\n" + "\n".join(outside))


if __name__ == "__main__":
    main()
