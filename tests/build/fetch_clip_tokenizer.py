import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fetch_clip_tokenizer",
    ROOT / "scripts" / "fetch_clip_tokenizer.py",
)
FETCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FETCH)


VOCAB = {"a": 0, "b": 1, "ab": 2, "<|startoftext|>": 3, "<|endoftext|>": 4}
CONFIG = {
    "bos_token": {"content": "<|startoftext|>"},
    "eos_token": {"content": "<|endoftext|>"},
    "unk_token": {"content": "<|endoftext|>"},
    "pad_token": "<|endoftext|>",
    "model_max_length": 77,
}


def payloads(**overrides):
    tokenizer = {"model": {"type": "BPE", "vocab": VOCAB, "merges": ["a b"]}}
    result = {
        "tokenizer.json": json.dumps(tokenizer).encode(),
        "tokenizer_config.json": json.dumps(CONFIG).encode(),
        "special_tokens_map.json": b"{}",
        "sd15_vocab.json": json.dumps(VOCAB).encode(),
        "sd15_merges.txt": b"#version: 0.2\na b\n",
        "sd15_tokenizer_config.json": json.dumps(CONFIG).encode(),
    }
    result.update(overrides)
    return result


class ClipTokenizerCacheTests(unittest.TestCase):
    def assets(self, payloads):
        return tuple(
            {
                "file": name,
                "source": f"https://invalid.test/{name}",
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for name, payload in payloads.items()
        )

    def ensure(self, cache, data, **kwargs):
        with mock.patch.object(FETCH, "ASSETS", self.assets(data)), mock.patch.object(
            FETCH, "_download"
        ) as download:
            download.side_effect = lambda asset, path: path.write_bytes(data[asset["file"]])
            first = FETCH.ensure(cache, **kwargs)
            second = FETCH.ensure(cache, offline=True)
            bundle = FETCH.bundle_sha256()
        return first, second, download.call_count, bundle

    def test_verified_bundle_download_is_atomic_and_reused(self):
        data = payloads()
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            first, second, calls, bundle = self.ensure(cache, data)
            self.assertEqual(first, second)
            self.assertEqual(calls, len(data))
            receipt = json.loads((first / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["bundle_sha256"], bundle)
            self.assertEqual(first.name, bundle)
            self.assertEqual([item["file"] for item in receipt["assets"]], sorted(data))

    def test_corrupt_asset_never_establishes_bundle(self):
        data = payloads()
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            with mock.patch.object(FETCH, "ASSETS", self.assets(data)), mock.patch.object(
                FETCH, "_download"
            ) as download:
                download.side_effect = lambda _asset, path: path.write_bytes(b"bad")
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    FETCH.ensure(cache)
            self.assertFalse(FETCH.cached_bundle(cache.resolve()).exists())

    def test_sd15_tokenizer_must_equal_the_tokenizer_json(self):
        # A pinned bundle whose SD 1.5 vocabulary differs from tokenizer.json
        # is refused: the example tokenizes with the SD 1.5 pipeline's files.
        data = payloads(**{"sd15_vocab.json": json.dumps({**VOCAB, "c": 5}).encode()})
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "vocabulary"):
                self.ensure(Path(temporary) / "cache", data)
        data = payloads(**{"sd15_merges.txt": b"#version: 0.2\nb a\n"})
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "merges"):
                self.ensure(Path(temporary) / "cache", data)
        config = dict(CONFIG, pad_token="<|startoftext|>")
        data = payloads(**{"sd15_tokenizer_config.json": json.dumps(config).encode()})
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "pad_token"):
                self.ensure(Path(temporary) / "cache", data)

    def test_offline_cache_miss_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "is not cached"):
                FETCH.ensure(Path(temporary), offline=True)

    def test_pins_both_repositories_at_fixed_revisions(self):
        sources = {asset["file"]: asset["source"] for asset in FETCH.ASSETS}
        self.assertTrue(
            sources["tokenizer.json"].startswith(
                "https://huggingface.co/openai/clip-vit-large-patch14/resolve/"
                "32bd64288804d66eefd0ccbe215aa642df71cc41/"
            )
        )
        self.assertTrue(
            sources["sd15_vocab.json"].startswith(
                "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/"
                "resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/tokenizer/"
            )
        )


if __name__ == "__main__":
    unittest.main()
