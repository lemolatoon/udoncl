import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fetch_sd15_vae", ROOT / "scripts" / "fetch_sd15_vae.py"
)
FETCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FETCH)
PAYLOAD = b"pinned-sd15-vae-weights"


def pinned(payload=PAYLOAD):
    return (
        mock.patch.object(FETCH, "WEIGHTS_SIZE", len(payload)),
        mock.patch.object(FETCH, "WEIGHTS_SHA256", hashlib.sha256(payload).hexdigest()),
    )


class Sd15VaeCacheTests(unittest.TestCase):
    def test_download_is_verified_published_and_reused(self):
        size, digest = pinned()
        with tempfile.TemporaryDirectory() as temporary, size, digest, mock.patch.object(
            FETCH, "_download"
        ) as download:
            cache = Path(temporary) / "cache"
            download.side_effect = lambda url, path: path.write_bytes(PAYLOAD)
            first = FETCH.ensure(cache, base_url="https://invalid.test/resolve/x")
            second = FETCH.ensure(cache, offline=True)
            self.assertEqual(first, second)
            self.assertEqual(first.name, "diffusion_pytorch_model.safetensors")
            self.assertEqual(first.read_bytes(), PAYLOAD)
            self.assertEqual(download.call_count, 1)
            self.assertIn(FETCH.WEIGHTS_FILE, download.call_args.args[0])
            receipt = json.loads((first.parent / FETCH.RECEIPT_FILE).read_text("utf-8"))
            self.assertEqual(receipt["revision"], FETCH.REVISION)

    def test_local_source_is_verified_instead_of_downloaded(self):
        size, digest = pinned()
        with tempfile.TemporaryDirectory() as temporary, size, digest, mock.patch.object(
            FETCH, "_download"
        ) as download:
            source = Path(temporary) / "local.safetensors"
            source.write_bytes(PAYLOAD)
            weights = FETCH.ensure(Path(temporary) / "cache", source=source)
            self.assertEqual(weights.read_bytes(), PAYLOAD)
            download.assert_not_called()

    def test_corrupt_file_never_establishes_cache_entry(self):
        size, digest = pinned()
        with tempfile.TemporaryDirectory() as temporary, size, digest:
            source = Path(temporary) / "local.safetensors"
            source.write_bytes(b"evil-sd15-vae-weights!!")
            cache = Path(temporary) / "cache"
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                FETCH.ensure(cache, source=source)
            self.assertFalse(FETCH.cached_directory(cache.resolve()).exists())

    def test_offline_cache_miss_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "not cached"):
                FETCH.ensure(Path(temporary) / "cache", offline=True)


if __name__ == "__main__":
    unittest.main()
