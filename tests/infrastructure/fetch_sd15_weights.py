import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fetch_sd15_weights", ROOT / "scripts" / "fetch_sd15_weights.py"
)
FETCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FETCH)
PAYLOAD = b"pinned-sd15-unet-weights"


def pinned(component, payload=PAYLOAD):
    file = FETCH.COMPONENTS[component][0]
    return mock.patch.dict(
        FETCH.COMPONENTS, {component: (file, len(payload), hashlib.sha256(payload).hexdigest())}
    )


class Sd15WeightsCacheTests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(FETCH.REVISION, "451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
        self.assertEqual(FETCH.COMPONENTS["unet"][1:], (
            1_719_125_304, "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21"))
        self.assertEqual(FETCH.COMPONENTS["text_encoder"][1:], (
            246_144_864, "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e"))

    def test_download_is_verified_published_and_reused(self):
        with tempfile.TemporaryDirectory() as temporary, pinned("unet"), mock.patch.object(
            FETCH, "_download"
        ) as download:
            cache = Path(temporary) / "cache"
            download.side_effect = lambda url, path: path.write_bytes(PAYLOAD)
            first = FETCH.ensure(cache, "unet", base_url="https://invalid.test/resolve/x")
            second = FETCH.ensure(cache, "unet", offline=True)
            self.assertEqual(first, second)
            self.assertEqual(first.name, "diffusion_pytorch_model.fp16.safetensors")
            self.assertEqual(download.call_count, 1)
            self.assertIn("unet/diffusion_pytorch_model.fp16.safetensors", download.call_args.args[0])
            receipt = json.loads((first.parent / "sd15_unet.json").read_text("utf-8"))
            self.assertEqual(receipt["revision"], FETCH.REVISION)

    def test_local_source_and_corruption(self):
        with tempfile.TemporaryDirectory() as temporary, pinned("text_encoder"), mock.patch.object(
            FETCH, "_download"
        ) as download:
            source = Path(temporary) / "local.safetensors"
            source.write_bytes(b"evil")
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                FETCH.ensure(Path(temporary) / "cache", "text_encoder", source=source)
            source.write_bytes(PAYLOAD)
            weights = FETCH.ensure(Path(temporary) / "cache", "text_encoder", source=source)
            self.assertEqual(weights.read_bytes(), PAYLOAD)
            download.assert_not_called()

    def test_offline_miss_and_unknown_component(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "not cached"):
                FETCH.ensure(Path(temporary) / "cache", "unet", offline=True)
            with self.assertRaisesRegex(RuntimeError, "unknown"):
                FETCH.ensure(Path(temporary) / "cache", "vae2")


if __name__ == "__main__":
    unittest.main()
