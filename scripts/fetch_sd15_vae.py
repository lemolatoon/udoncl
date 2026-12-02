"""Fetch the pinned Stable Diffusion 1.5 VAE weights into a verified cache.

The fp32 safetensors file of the VAE (encoder and decoder) of
stable-diffusion-v1-5/stable-diffusion-v1-5 is downloaded, verified, and
published under its SHA-256 next to a receipt. examples/sd builds its decoder
graph from it. With --source a local copy of the same file is verified and
published instead of downloading it; --offline only resolves the cache.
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


REPOSITORY = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
WEIGHTS_FILE = "vae/diffusion_pytorch_model.safetensors"
WEIGHTS_SIZE = 334_643_276
WEIGHTS_SHA256 = "a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c"
RECEIPT_FILE = "sd15_vae.json"
DEFAULT_BASE_URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"


def default_cache() -> Path:
    override = os.environ.get("UDONCL_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[1] / ".deps" / "models"


def cached_directory(cache: Path) -> Path:
    return cache / "sha256" / WEIGHTS_SHA256


def cached_weights(cache: Path) -> Path:
    return cached_directory(cache) / WEIGHTS_FILE.rsplit("/", 1)[-1]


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
        "file": WEIGHTS_FILE,
        "size": WEIGHTS_SIZE,
        "sha256": WEIGHTS_SHA256,
    }


def _verify_weights(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError(f"SD 1.5 VAE weights are missing: {path}")
    if path.stat().st_size != WEIGHTS_SIZE:
        raise RuntimeError(
            "SD 1.5 VAE weights size mismatch: "
            f"expected {WEIGHTS_SIZE}, got {path.stat().st_size}: {path}"
        )
    digest = _digest(path)
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(
            "SD 1.5 VAE weights SHA-256 mismatch: "
            f"expected {WEIGHTS_SHA256}, got {digest}: {path}"
        )


def verify(root: Path) -> None:
    _verify_weights(root / WEIGHTS_FILE.rsplit("/", 1)[-1])
    receipt_path = root / RECEIPT_FILE
    if not receipt_path.is_file():
        raise RuntimeError(f"SD 1.5 VAE receipt is missing: {receipt_path}")
    if json.loads(receipt_path.read_text(encoding="utf-8")) != _receipt():
        raise RuntimeError(f"SD 1.5 VAE receipt mismatch: {receipt_path}")


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "udoncl-sd15-vae/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)


def ensure(
    cache: Path,
    *,
    offline: bool = False,
    source: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> Path:
    destination = cached_directory(cache.resolve())
    weights = cached_weights(cache.resolve())
    if destination.exists():
        verify(destination)
        return weights
    if offline:
        raise RuntimeError(f"SD 1.5 VAE weights are not cached: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="sd15-vae.", suffix=".part", dir=destination.parent))
    try:
        local = temporary / weights.name
        if source is not None:
            shutil.copyfile(source, local)
        else:
            _download(f"{base_url.rstrip('/')}/{WEIGHTS_FILE}?download=true", local)
        _verify_weights(local)
        (temporary / RECEIPT_FILE).write_text(
            json.dumps(_receipt(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--source", type=Path, help="a local copy of the pinned file")
    args = parser.parse_args()
    try:
        weights = ensure(args.cache, offline=args.offline, source=args.source)
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        parser.exit(1, f"{error}\n")
    print(weights)


if __name__ == "__main__":
    main()
