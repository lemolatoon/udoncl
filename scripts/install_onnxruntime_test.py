"""Install the pinned ONNX Runtime CPU C++ SDK used by Native Device tests."""

import argparse
import json
from pathlib import Path
import platform
import tarfile
import tempfile
import zipfile

from install_llvm import digest, download, find_prefix


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "cmake/onnxruntime-test-lock.json"
RECEIPT = ".udoncl-onnxruntime-test.json"


def archive_spec(lock, host):
    return lock[f"{host}_x64_archive"]


def sdk_contents(prefix, version, host):
    libraries = (
        ("lib/onnxruntime.dll", "lib/onnxruntime.lib")
        if host == "windows"
        else ("lib/libonnxruntime.so", "lib/libonnxruntime.so.1")
    )
    required = (
        "VERSION_NUMBER",
        "include/onnxruntime_c_api.h",
        "include/onnxruntime_cxx_api.h",
        "include/onnxruntime_cxx_inline.h",
        *libraries,
    )
    for name in required:
        if not (prefix / name).is_file():
            raise RuntimeError(f"Incomplete ONNX Runtime test SDK: missing {prefix / name}")
    actual = (prefix / "VERSION_NUMBER").read_text(encoding="utf-8").strip()
    if actual != version:
        raise RuntimeError(f"ONNX Runtime test SDK version {actual!r} does not match {version}")
    files = {}
    for path in sorted(prefix.rglob("*")):
        if path.name == RECEIPT:
            continue
        name = path.relative_to(prefix).as_posix()
        if path.is_symlink():
            if not path.resolve().is_relative_to(prefix.resolve()) or not path.is_file():
                raise RuntimeError(f"Invalid ONNX Runtime test SDK library link: {path}")
            files[name] = {"link": path.readlink().as_posix()}
        elif path.is_file():
            files[name] = {"sha256": digest(path)}
    return {
        "version": version,
        "platform": host,
        "files": files,
    }


def receipt(prefix, lock, host):
    contents = sdk_contents(prefix, lock["version"], host)
    contents["archive"] = archive_spec(lock, host)
    return contents


def validate(prefix, lock, host):
    marker = prefix / RECEIPT
    if not marker.is_file():
        raise RuntimeError(f"ONNX Runtime test SDK receipt is missing: {marker}")
    if json.loads(marker.read_text(encoding="utf-8")) != receipt(prefix, lock, host):
        raise RuntimeError(f"ONNX Runtime test SDK contents do not match the lock and receipt: {prefix}")


def install(prefix, lock, host):
    if prefix.exists():
        validate(prefix, lock, host)
        print(f"Using verified ONNX Runtime test SDK: {prefix}")
        return

    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="udoncl-ort-test-", dir=prefix.parent) as temporary:
        staging = Path(temporary)
        archive = download(archive_spec(lock, host), staging)
        extracted = staging / "extracted"
        extracted.mkdir()
        if host == "windows":
            with zipfile.ZipFile(archive) as package:
                package.extractall(extracted)
        else:
            with tarfile.open(archive, "r:gz") as package:
                package.extractall(extracted, filter="data")
        candidate = find_prefix(extracted, "VERSION_NUMBER")
        contents = receipt(candidate, lock, host)
        (candidate / RECEIPT).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
        try:
            candidate.rename(prefix)
        except OSError:
            if not prefix.is_dir():
                raise
            validate(prefix, lock, host)
    print(f"Installed ONNX Runtime test SDK: {prefix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=ROOT / ".deps/onnxruntime-test")
    parser.add_argument("--check", action="store_true", help="Verify the installed SDK")
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    host = platform.system().lower()
    if host not in ("linux", "windows") or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.exit(1, "The ONNX Runtime test SDK supports Linux and Windows x64\n")
    try:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        if args.check:
            validate(prefix, lock, host)
            print(f"Validated ONNX Runtime test SDK: {prefix}")
        else:
            install(prefix, lock, host)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
