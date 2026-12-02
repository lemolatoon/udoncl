"""Tests of examples/sd/generate_vae_onnx.py that need no weights.

The Host's fixed latent (sd_latent.h), the raw latent of the oracle and the
README promise the same seeded stream; these pin its first values, the
agreement of the header and raw outputs, and the checkpoint reader's
contract.
"""

from __future__ import annotations

import array
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/sd"))

import generate_vae_onnx as generator  # noqa: E402


def safetensors(entries):
    header, payload = {}, b""
    for name, (dtype, shape, raw) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload += raw
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + payload


class FixedLatentTests(unittest.TestCase):
    def test_stream_is_pinned(self):
        words = struct.unpack("<4I", generator.fixed_latent(4).tobytes())
        self.assertEqual(words, (0xBF32192C, 0xBFA18BA1, 0x3F246251, 0xBE856200))

    def test_prefix_is_stable(self):
        self.assertEqual(generator.fixed_latent(7).tolist(), generator.fixed_latent(9).tolist()[:7])

    def test_samples_are_standard_normal(self):
        values = generator.fixed_latent(16384)
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        self.assertLess(abs(mean), 0.05)
        self.assertLess(abs(variance - 1.0), 0.05)


class CheckpointTests(unittest.TestCase):
    def test_reader_rejects_non_float32(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "w.safetensors"
            path.write_bytes(safetensors({"a": ("F16", [2], b"\0" * 4)}))
            with self.assertRaisesRegex(RuntimeError, "F16, expected F32"):
                generator.read_safetensors(path)

    def test_transposed_matrix(self):
        values = array.array("f", range(6)).tobytes()
        self.assertEqual(
            array.array("f", generator.transposed((2, 3), values)).tolist(),
            [0.0, 3.0, 1.0, 4.0, 2.0, 5.0],
        )

    def test_missing_tensor_fails(self):
        # Every decoder tensor comes from the checkpoint; none is invented.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "w.safetensors"
            path.write_bytes(safetensors({}))
            result = subprocess.run(
                [sys.executable, ROOT / "examples/sd/generate_vae_onnx.py", path,
                 "-o", Path(directory) / "m.onnx", "--latent-side", "1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("post_quant_conv.weight", result.stderr)


class OutputTests(unittest.TestCase):
    def test_header_and_raw_latent_agree(self):
        latent = generator.fixed_latent(4 * 3 * 3)
        with tempfile.TemporaryDirectory() as directory:
            header, raw = Path(directory) / "l.h", Path(directory) / "l.bin"
            generator.write_latent(latent, 3, header, raw)
            self.assertEqual(raw.read_bytes(), latent.tobytes())
            text = header.read_text(encoding="utf-8")
            self.assertIn("#define SD_LATENT_WORDS 36\n", text)
            words = [int(item.strip().rstrip("u"), 16)
                     for item in text.split("{", 1)[1].split("}", 1)[0].split(",") if item.strip()]
            self.assertEqual(struct.pack(f"<{len(words)}I", *words), latent.tobytes())


if __name__ == "__main__":
    unittest.main()
