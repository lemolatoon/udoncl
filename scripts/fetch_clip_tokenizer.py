"""Fetch the pinned CLIP ViT-L/14 tokenizer assets into a verified atomic cache.

usage: fetch_clip_tokenizer.py [--cache DIR] [--offline]

The bundle is the Hugging Face `tokenizer.json`, `tokenizer_config.json` and
`special_tokens_map.json` of openai/clip-vit-large-patch14, the tokenizer of
the Stable Diffusion 1.5 text encoder, plus the slow-tokenizer files that the
SD 1.5 pipeline itself loads (`tokenizer/` of
stable-diffusion-v1-5/stable-diffusion-v1-5), stored as `sd15_*`. Every file
is pinned by repository revision, size and SHA-256. Before a bundle is
published the script also checks that the SD 1.5 vocabulary and merges are
exactly those of `tokenizer.json` and that both configurations name the same
special tokens, padding token and model_max_length, so the tables compiled
from `tokenizer.json` tokenize as the SD 1.5 pipeline does. The bundle
directory is printed.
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


CLIP_REPOSITORY = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
SD15_REPOSITORY = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD15_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
_CLIP = f"https://huggingface.co/{CLIP_REPOSITORY}/resolve/{CLIP_REVISION}"
_SD15 = f"https://huggingface.co/{SD15_REPOSITORY}/resolve/{SD15_REVISION}/tokenizer"
# These files are stored in Git, not LFS, so the Hub reports only their Git
# blob SHA-1. Each SHA-256 below was pinned from a download whose Git blob
# SHA-1 matched the Hub tree listing at its revision.
ASSETS = (
    {
        "file": "tokenizer.json",
        "source": f"{_CLIP}/tokenizer.json",
        "size": 2_224_003,
        "sha256": "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    },
    {
        "file": "tokenizer_config.json",
        "source": f"{_CLIP}/tokenizer_config.json",
        "size": 905,
        "sha256": "deef455e52fa5e8151e339add0582e4235f066009601360999d3a9cda83b1129",
    },
    {
        "file": "special_tokens_map.json",
        "source": f"{_CLIP}/special_tokens_map.json",
        "size": 389,
        "sha256": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    },
    {
        "file": "sd15_vocab.json",
        "source": f"{_SD15}/vocab.json",
        "size": 1_059_962,
        "sha256": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    },
    {
        "file": "sd15_merges.txt",
        "source": f"{_SD15}/merges.txt",
        "size": 524_619,
        "sha256": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    },
    {
        "file": "sd15_tokenizer_config.json",
        "source": f"{_SD15}/tokenizer_config.json",
        "size": 806,
        "sha256": "00439066fcba73de57644cf41e4e3b9f2dbb09d7f3fc2005898ba52399045882",
    },
)
# The configuration fields that must agree between the two repositories.
SPECIAL_FIELDS = ("bos_token", "eos_token", "unk_token", "pad_token", "model_max_length")


def default_cache() -> Path:
    override = os.environ.get("UDONCL_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[1] / ".deps" / "models"


def _canonical_assets() -> list[dict[str, object]]:
    return sorted((dict(asset) for asset in ASSETS), key=lambda asset: str(asset["file"]))


def bundle_sha256() -> str:
    payload = json.dumps(
        {"assets": _canonical_assets()},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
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
        raise RuntimeError(f"CLIP tokenizer asset is missing: {path}")
    expected_size = int(asset["size"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            "CLIP tokenizer asset size mismatch: "
            f"expected {expected_size}, got {actual_size}: {path}"
        )
    expected_digest = str(asset["sha256"])
    actual_digest = _digest(path)
    if actual_digest != expected_digest:
        raise RuntimeError(
            "CLIP tokenizer asset SHA-256 mismatch: "
            f"expected {expected_digest}, got {actual_digest}: {path}"
        )


def _token(value) -> object:
    return value.get("content") if isinstance(value, dict) else value


def check_sd15_equivalence(root: Path) -> None:
    """The SD 1.5 slow-tokenizer files describe the tokenizer of `tokenizer.json`."""

    def load(name: str):
        return json.loads((root / name).read_text(encoding="utf-8"))

    model = load("tokenizer.json").get("model") or {}
    if load("sd15_vocab.json") != model.get("vocab"):
        raise RuntimeError("the SD 1.5 vocabulary differs from tokenizer.json")
    lines = (root / "sd15_merges.txt").read_text(encoding="utf-8").split("\n")
    merges = [line for line in lines[1:] if line]
    expected = [" ".join(item) if isinstance(item, list) else item for item in model.get("merges") or []]
    if not lines[0].startswith("#version") or merges != expected:
        raise RuntimeError("the SD 1.5 merges differ from tokenizer.json")
    clip = load("tokenizer_config.json")
    sd15 = load("sd15_tokenizer_config.json")
    for field in SPECIAL_FIELDS:
        if _token(clip.get(field)) != _token(sd15.get(field)):
            raise RuntimeError(f"the SD 1.5 tokenizer configuration differs in {field}")


def verify(root: Path, *, require_receipt: bool = True) -> None:
    for asset in _canonical_assets():
        _verify_asset(root, asset)
    check_sd15_equivalence(root)
    if require_receipt:
        receipt_path = root / "receipt.json"
        if not receipt_path.is_file():
            raise RuntimeError(f"CLIP tokenizer receipt is missing: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt != _receipt():
            raise RuntimeError(f"CLIP tokenizer receipt mismatch: {receipt_path}")


def _receipt() -> dict[str, object]:
    return {"bundle_sha256": bundle_sha256(), "assets": _canonical_assets()}


def _download(asset: dict[str, object], destination: Path) -> None:
    request = urllib.request.Request(
        f"{asset['source']}?download=true",
        headers={"User-Agent": "udoncl-clip-tokenizer/1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)


def ensure(cache: Path, *, offline: bool = False) -> Path:
    destination = cached_bundle(cache.resolve())
    if destination.exists():
        verify(destination)
        return destination
    if offline:
        raise RuntimeError(f"CLIP tokenizer is not cached: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="tokenizer.", dir=destination.parent))
    try:
        for asset in _canonical_assets():
            _download(asset, temporary / str(asset["file"]))
            _verify_asset(temporary, asset)
        (temporary / "receipt.json").write_text(
            json.dumps(_receipt(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
