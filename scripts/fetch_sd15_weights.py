"""Fetch pinned Stable Diffusion 1.5 UNet or text encoder weights.

usage: fetch_sd15_weights.py COMPONENT [--cache DIR] [--offline] [--source FILE]

COMPONENT is unet or text_encoder: the fp16 safetensors file of that
component of stable-diffusion-v1-5/stable-diffusion-v1-5 at a pinned
revision. It is downloaded, verified against its pinned size and SHA-256,
and published under its SHA-256 next to a receipt, as
scripts/fetch_sd15_vae.py does for the VAE. With --source a local copy of
the same file is verified and published instead of downloading it;
--offline only resolves the cache. The path of the cached file is printed.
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
DEFAULT_BASE_URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"
# Component -> (file in the repository, size, SHA-256).
COMPONENTS = {
    "unet": (
        "unet/diffusion_pytorch_model.fp16.safetensors",
        1_719_125_304,
        "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    ),
    "text_encoder": (
        "text_encoder/model.fp16.safetensors",
        246_144_864,
        "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
    ),
}


def default_cache() -> Path:
    override = os.environ.get("UDONCL_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[1] / ".deps" / "models"


def receipt_name(component: str) -> str:
    return f"sd15_{component}.json"


def cached_directory(cache: Path, component: str) -> Path:
    return cache / "sha256" / COMPONENTS[component][2]


def cached_weights(cache: Path, component: str) -> Path:
    return cached_directory(cache, component) / COMPONENTS[component][0].rsplit("/", 1)[-1]


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _receipt(component: str) -> dict[str, object]:
    file, size, sha256 = COMPONENTS[component]
    return {"repository": REPOSITORY, "revision": REVISION, "file": file, "size": size, "sha256": sha256}


def _verify_weights(path: Path, component: str) -> None:
    _, size, sha256 = COMPONENTS[component]
    label = f"SD 1.5 {component} weights"
    if not path.is_file():
        raise RuntimeError(f"{label} are missing: {path}")
    if path.stat().st_size != size:
        raise RuntimeError(f"{label} size mismatch: expected {size}, got {path.stat().st_size}: {path}")
    digest = _digest(path)
    if digest != sha256:
        raise RuntimeError(f"{label} SHA-256 mismatch: expected {sha256}, got {digest}: {path}")


def verify(root: Path, component: str) -> None:
    _verify_weights(root / COMPONENTS[component][0].rsplit("/", 1)[-1], component)
    receipt = root / receipt_name(component)
    if not receipt.is_file():
        raise RuntimeError(f"SD 1.5 {component} receipt is missing: {receipt}")
    if json.loads(receipt.read_text(encoding="utf-8")) != _receipt(component):
        raise RuntimeError(f"SD 1.5 {component} receipt mismatch: {receipt}")


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "udoncl-sd15-weights/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)


def ensure(
    cache: Path,
    component: str,
    *,
    offline: bool = False,
    source: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> Path:
    if component not in COMPONENTS:
        raise RuntimeError(f"unknown SD 1.5 component {component!r}; choose from {', '.join(COMPONENTS)}")
    destination = cached_directory(cache.resolve(), component)
    weights = cached_weights(cache.resolve(), component)
    if destination.exists():
        verify(destination, component)
        return weights
    if offline:
        raise RuntimeError(f"SD 1.5 {component} weights are not cached: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f"sd15-{component}.", suffix=".part", dir=destination.parent))
    try:
        local = temporary / weights.name
        if source is not None:
            shutil.copyfile(source, local)
        else:
            _download(f"{base_url.rstrip('/')}/{COMPONENTS[component][0]}?download=true", local)
        _verify_weights(local, component)
        (temporary / receipt_name(component)).write_text(
            json.dumps(_receipt(component), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify(temporary, component)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=sorted(COMPONENTS))
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--source", type=Path, help="a local copy of the pinned file")
    args = parser.parse_args()
    try:
        weights = ensure(args.cache, args.component, offline=args.offline, source=args.source)
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        parser.exit(1, f"{error}\n")
    print(weights)


if __name__ == "__main__":
    main()
