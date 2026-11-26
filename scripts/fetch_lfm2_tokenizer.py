"""Fetch the pinned LFM2.5-1.2B-JP tokenizer assets into a verified atomic cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request


REPOSITORY = "LiquidAI/LFM2.5-1.2B-JP-202606-ONNX"
REVISION = "01b5a0a33d22253d5ee52b367d2375eeb113b7cd"
# These files are stored in Git, not LFS, so the Hub reports only their Git
# blob SHA-1. Each SHA-256 below was pinned from a download whose Git blob
# SHA-1 matched the Hub tree listing at REVISION.
ASSETS = (
    {
        "file": "chat_template.jinja",
        "size": 1_296,
        "sha256": "89e790f027916b5a2bca145a6a8454e06ffc7a5043bf3b6d97829aff86bb543f",
    },
    {
        "file": "config.json",
        "size": 1_412,
        "sha256": "23475feba5373243b057fdd399cdbf938d0c6ceac4628c870541ab3631634eb5",
    },
    {
        "file": "generation_config.json",
        "size": 131,
        "sha256": "85fa3172f3838eefa602843e3d97fbf532aeb585e0d7fb869dcd17c268e77f45",
    },
    {
        "file": "tokenizer.json",
        "size": 4_733_020,
        "sha256": "d7a0ab0fc22e41ec8c6d7450a9ff9ce40e196ec5e5a2fa6a2105e064e0514ed7",
    },
    {
        "file": "tokenizer_config.json",
        "size": 1_897,
        "sha256": "f19ca61d033d85fafb423a8ec530ab1d9369975de32dab4b51851c19d889ec43",
    },
)
DEFAULT_BASE_URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"


def default_cache() -> Path:
    override = os.environ.get("UDONCL_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[1] / ".deps" / "models"


def _canonical_assets() -> list[dict[str, object]]:
    return sorted((dict(asset) for asset in ASSETS), key=lambda asset: str(asset["file"]))


def bundle_sha256() -> str:
    description = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "assets": _canonical_assets(),
    }
    payload = json.dumps(
        description, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cached_bundle(cache: Path) -> Path:
    return cache / "tokenizers" / "sha256" / bundle_sha256()


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_asset(root: Path, asset: dict[str, object]) -> None:
    path = root / str(asset["file"])
    if not path.is_file():
        raise RuntimeError(f"LFM2 tokenizer asset is missing: {path}")
    expected_size = int(asset["size"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            "LFM2 tokenizer asset size mismatch: "
            f"expected {expected_size}, got {actual_size}: {path}"
        )
    expected_digest = str(asset["sha256"])
    actual_digest = _digest(path)
    if actual_digest != expected_digest:
        raise RuntimeError(
            "LFM2 tokenizer asset SHA-256 mismatch: "
            f"expected {expected_digest}, got {actual_digest}: {path}"
        )


def verify(root: Path, *, require_receipt: bool = True) -> None:
    for asset in _canonical_assets():
        _verify_asset(root, asset)
    if require_receipt:
        receipt_path = root / "receipt.json"
        if not receipt_path.is_file():
            raise RuntimeError(f"LFM2 tokenizer receipt is missing: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        expected = {
            "repository": REPOSITORY,
            "revision": REVISION,
            "bundle_sha256": bundle_sha256(),
            "assets": _canonical_assets(),
        }
        if receipt != expected:
            raise RuntimeError(f"LFM2 tokenizer receipt mismatch: {receipt_path}")


def _download(asset: dict[str, object], destination: Path) -> None:
    request = urllib.request.Request(
        str(asset["url"]),
        headers={"User-Agent": "udoncl-lfm2-tokenizer/1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)


def ensure(
    cache: Path,
    *,
    offline: bool = False,
    base_url: str = DEFAULT_BASE_URL,
) -> Path:
    destination = cached_bundle(cache.resolve())
    if destination.exists():
        verify(destination)
        return destination
    if offline:
        raise RuntimeError(f"LFM2 tokenizer is not cached: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="tokenizer.", dir=destination.parent))
    try:
        for expected in _canonical_assets():
            downloadable = dict(expected)
            downloadable["url"] = f"{base_url.rstrip('/')}/{expected['file']}?download=true"
            _download(downloadable, temporary / str(expected["file"]))
            _verify_asset(temporary, expected)
        receipt = {
            "repository": REPOSITORY,
            "revision": REVISION,
            "bundle_sha256": bundle_sha256(),
            "assets": _canonical_assets(),
        }
        (temporary / "receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        bundle = ensure(args.cache, offline=args.offline)
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        parser.exit(1, f"{error}\n")
    print(bundle)


if __name__ == "__main__":
    main()
