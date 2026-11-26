import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fetch_lfm2_onnx", ROOT / "scripts" / "fetch_lfm2_onnx.py"
)
FETCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FETCH)


def _assets(payloads):
    return tuple(
        {
            "file": name,
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        for name, payload in payloads.items()
    )


class Lfm2ModelCacheTests(unittest.TestCase):
    def test_graph_and_external_data_are_published_together_and_reused(self):
        payloads = {
            "onnx/model_q4.onnx": b"pinned-lfm2-graph",
            "onnx/model_q4.onnx_data": b"pinned-lfm2-weights",
        }
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            with mock.patch.object(FETCH, "ASSETS", _assets(payloads)), mock.patch.object(
                FETCH, "_download"
            ) as download:
                download.side_effect = lambda url, path: path.write_bytes(
                    payloads[url.split("/resolve/x/", 1)[1].split("?", 1)[0]]
                )
                first = FETCH.ensure(cache, base_url="https://invalid.test/resolve/x")
                second = FETCH.ensure(cache, offline=True)
            self.assertEqual(first, second)
            self.assertEqual(first.name, "model_q4.onnx")
            self.assertEqual(first.read_bytes(), payloads["onnx/model_q4.onnx"])
            self.assertEqual(
                (first.parent / "model_q4.onnx_data").read_bytes(),
                payloads["onnx/model_q4.onnx_data"],
            )
            self.assertEqual(download.call_count, len(payloads))
            receipt = json.loads(
                (first.parent / FETCH.RECEIPT_FILE).read_text(encoding="utf-8")
            )
            self.assertEqual(receipt["repository"], FETCH.REPOSITORY)
            self.assertEqual(receipt["revision"], FETCH.REVISION)
            self.assertEqual(
                [asset["file"] for asset in receipt["assets"]], list(payloads)
            )

    def test_corrupt_external_data_never_establishes_cache_entry(self):
        payloads = {
            "onnx/model_q4.onnx": b"good-graph",
            "onnx/model_q4.onnx_data": b"good-weights",
        }
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            with mock.patch.object(FETCH, "ASSETS", _assets(payloads)), mock.patch.object(
                FETCH, "_download"
            ) as download:
                download.side_effect = lambda url, path: path.write_bytes(
                    b"good-graph" if url.split("?", 1)[0].endswith(".onnx") else b"evil-weights"
                )
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    FETCH.ensure(cache, base_url="https://invalid.test")
            self.assertFalse(FETCH.cached_directory(cache.resolve()).exists())
            self.assertEqual(list((cache / "sha256").iterdir()), [])

    def test_offline_cache_miss_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "is not cached"):
                FETCH.ensure(Path(temporary), offline=True)

    def test_pinned_external_data_sits_next_to_graph(self):
        graph, data = FETCH.ASSETS
        self.assertEqual(graph["file"].rsplit("/", 1)[0], data["file"].rsplit("/", 1)[0])
        self.assertEqual(data["file"], graph["file"] + "_data")


if __name__ == "__main__":
    unittest.main()
