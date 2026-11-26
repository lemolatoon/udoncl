"""Fetch the pinned LFM2.5-1.2B-JP Q4 ONNX model into a verified cache.

The graph stores its weights in an external-data file. Both files are
downloaded, verified, and published together under the graph's SHA-256 so the
external-data file sits next to the graph under the filename it references.
"""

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
MODEL_FILE = "onnx/model_q4.onnx"
MODEL_SIZE = 173_643
MODEL_SHA256 = "8e7e36552fcd7820a014a46330ab9f1916de8176ffbdf291ec5ce1ce03dcde29"
EXTERNAL_DATA_FILE = "onnx/model_q4.onnx_data"
EXTERNAL_DATA_SIZE = 833_871_872
EXTERNAL_DATA_SHA256 = "0875224dbd7e685200d23bebbaeee7c19e4fa31e627c372e47f4cad81b906ebf"
OPERATOR_SCHEMA_VERSION = 1
RECEIPT_FILE = "model_q4.json"
ASSETS = (
    {"file": MODEL_FILE, "size": MODEL_SIZE, "sha256": MODEL_SHA256},
    {
        "file": EXTERNAL_DATA_FILE,
        "size": EXTERNAL_DATA_SIZE,
        "sha256": EXTERNAL_DATA_SHA256,
    },
)
DEFAULT_BASE_URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"


def default_cache() -> Path:
    override = os.environ.get("UDONCL_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[1] / ".deps" / "models"


def _local_name(asset: dict[str, object]) -> str:
    return str(asset["file"]).rsplit("/", 1)[-1]


def cached_directory(cache: Path) -> Path:
    return cache / "sha256" / MODEL_SHA256


def cached_model(cache: Path) -> Path:
    return cached_directory(cache) / _local_name(ASSETS[0])


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _receipt() -> dict[str, object]:
    return {
        "repository": REPOSITORY,
        "revision": REVISION,
        "assets": [dict(asset) for asset in ASSETS],
        "operator_schema_version": OPERATOR_SCHEMA_VERSION,
    }


def _verify_asset(root: Path, asset: dict[str, object]) -> None:
    path = root / _local_name(asset)
    if not path.is_file():
        raise RuntimeError(f"LFM2 model file is missing: {path}")
    expected_size = int(asset["size"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            "LFM2 model file size mismatch: "
            f"expected {expected_size}, got {actual_size}: {path}"
        )
    expected_digest = str(asset["sha256"])
    actual_digest = _digest(path)
    if actual_digest != expected_digest:
        raise RuntimeError(
            "LFM2 model file SHA-256 mismatch: "
            f"expected {expected_digest}, got {actual_digest}: {path}"
        )


def verify(root: Path, *, require_receipt: bool = True) -> None:
    for asset in ASSETS:
        _verify_asset(root, asset)
    if require_receipt:
        receipt_path = root / RECEIPT_FILE
        if not receipt_path.is_file():
            raise RuntimeError(f"LFM2 model receipt is missing: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt != _receipt():
            raise RuntimeError(f"LFM2 model receipt mismatch: {receipt_path}")


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "udoncl-lfm2-acceptance/1"},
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
    destination = cached_directory(cache.resolve())
    model = destination / _local_name(ASSETS[0])
    if destination.exists():
        verify(destination)
        return model
    if offline:
        raise RuntimeError(f"LFM2 model is not cached: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="lfm2.", suffix=".part", dir=destination.parent))
    try:
        for asset in ASSETS:
            url = f"{base_url.rstrip('/')}/{asset['file']}?download=true"
            _download(url, temporary / _local_name(asset))
            _verify_asset(temporary, asset)
        (temporary / RECEIPT_FILE).write_text(
            json.dumps(_receipt(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        model = ensure(args.cache, offline=args.offline)
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        parser.exit(1, f"{error}\n")
    print(model)


if __name__ == "__main__":
    main()
