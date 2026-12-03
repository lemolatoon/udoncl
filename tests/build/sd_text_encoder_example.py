"""Tests of the SD 1.5 text encoder example that need no weights.

examples/sd/generate_text_encoder_onnx.py is run on small random
checkpoints of the CLIPTextModel layout (the real one is 77 positions, 768
channels and 12 layers) and its graph, computed by ONNX Runtime without
graph optimizations, is compared with a NumPy transcription of
transformers' CLIPTextModel; its int4 weights with the same transcription
of the blocked DequantizeLinear. The prompt header and the prompts of the
oracle are pinned.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/sd"))
sys.path.insert(0, str(ROOT / "runtime/onnx"))

import generate_text_encoder_onnx as generator  # noqa: E402

INT4_BLOCK = 32


def safetensors(entries):
    header, payload = {}, b""
    for name, (dtype, shape, raw) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload += raw
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + payload


def checkpoint(seed, vocabulary=50, tokens=9, width=128, layers=2):
    """A random CLIPTextModel checkpoint of these shapes, float16 values."""
    rng = np.random.default_rng(seed)
    tensors = {}

    def add(name, shape, scale=0.1, offset=0.0):
        tensors[name] = (offset + scale * rng.standard_normal(shape)).astype(np.float16)

    add("text_model.embeddings.token_embedding.weight", (vocabulary, width), 1.0)
    add("text_model.embeddings.position_embedding.weight", (tokens, width), 0.5)
    for index in range(layers):
        prefix = f"text_model.encoder.layers.{index}"
        for norm in ("layer_norm1", "layer_norm2"):
            add(f"{prefix}.{norm}.weight", (width,), 0.1, 1.0)
            add(f"{prefix}.{norm}.bias", (width,))
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add(f"{prefix}.self_attn.{projection}.weight", (width, width), 1.0 / np.sqrt(width))
            add(f"{prefix}.self_attn.{projection}.bias", (width,))
        add(f"{prefix}.mlp.fc1.weight", (4 * width, width), 1.0 / np.sqrt(width))
        add(f"{prefix}.mlp.fc1.bias", (4 * width,))
        add(f"{prefix}.mlp.fc2.weight", (width, 4 * width), 1.0 / np.sqrt(4 * width))
        add(f"{prefix}.mlp.fc2.bias", (width,))
    add("text_model.final_layer_norm.weight", (width,), 0.1, 1.0)
    add("text_model.final_layer_norm.bias", (width,))
    return tensors


def write_checkpoint(path, tensors):
    entries = {name: ("F16", list(value.shape), value.astype("<f2").tobytes()) for name, value in tensors.items()}
    entries["text_model.embeddings.position_ids"] = (
        "I64", [1, tensors["text_model.embeddings.position_embedding.weight"].shape[0]],
        np.arange(tensors["text_model.embeddings.position_embedding.weight"].shape[0], dtype="<i8").tobytes())
    path.write_bytes(safetensors(entries))


def int4_blocks(weight):
    """A linear weight [out, in] as the generator's int4 values read back:
    blocks of 32 input channels, scale max |w| / 7, round half to even."""
    values = weight.astype(np.float64)
    rows, columns = values.shape
    blocks = -(-columns // INT4_BLOCK)
    padded = np.zeros((rows, blocks * INT4_BLOCK))
    padded[:, :columns] = values
    grouped = padded.reshape(rows, blocks, INT4_BLOCK)
    scales = (np.abs(grouped).max(axis=-1) / 7.0).astype(np.float32)
    safe = np.where(scales == 0, 1.0, scales.astype(np.float64))
    quantized = np.clip(np.rint(grouped / safe[..., None]), -8, 7)
    return (quantized * scales[..., None].astype(np.float64)).reshape(rows, -1)[:, :columns]


def reference(tensors, input_ids, int4=False):
    """transformers' CLIPTextModel last_hidden_state, in float64."""
    weight = {name: value.astype(np.float64) for name, value in tensors.items()}
    batch, tokens = input_ids.shape
    width = weight["text_model.embeddings.token_embedding.weight"].shape[1]
    heads = width // 64

    def linear(x, prefix):
        w = weight[prefix + ".weight"]
        if int4:
            w = int4_blocks(w)
        return x @ w.T + weight[prefix + ".bias"]

    def layer_norm(x, prefix):
        mean = x.mean(-1, keepdims=True)
        variance = ((x - mean) ** 2).mean(-1, keepdims=True)
        return (x - mean) / np.sqrt(variance + 1e-5) * weight[prefix + ".weight"] + weight[prefix + ".bias"]

    def split(x):
        return x.reshape(batch, tokens, heads, 64).transpose(0, 2, 1, 3)

    x = weight["text_model.embeddings.token_embedding.weight"][input_ids]
    x = x + weight["text_model.embeddings.position_embedding.weight"][:tokens]
    causal = np.triu(np.full((tokens, tokens), -np.inf), 1)
    index = 0
    while f"text_model.encoder.layers.{index}.self_attn.q_proj.weight" in weight:
        prefix = f"text_model.encoder.layers.{index}"
        h = layer_norm(x, prefix + ".layer_norm1")
        q = split(linear(h, prefix + ".self_attn.q_proj") * 0.125)
        k = split(linear(h, prefix + ".self_attn.k_proj"))
        v = split(linear(h, prefix + ".self_attn.v_proj"))
        scores = q @ k.transpose(0, 1, 3, 2) + causal
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        mixed = (scores / scores.sum(-1, keepdims=True)) @ v
        x = x + linear(mixed.transpose(0, 2, 1, 3).reshape(batch, tokens, width), prefix + ".self_attn.out_proj")
        h = linear(layer_norm(x, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        h = h / (1.0 + np.exp(-1.702 * h))
        x = x + linear(h, prefix + ".mlp.fc2")
        index += 1
    return layer_norm(x, "text_model.final_layer_norm")


def run_generator(directory, tensors, *arguments):
    weights = directory / "w.safetensors"
    write_checkpoint(weights, tensors)
    sys_argv = sys.argv
    sys.argv = ["generate_text_encoder_onnx.py", str(weights), "-o", str(directory / "m.onnx"), *arguments]
    try:
        generator.main()
    finally:
        sys.argv = sys_argv
    return directory / "m.onnx"


def evaluate(model, input_ids):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return session.run(None, {"input_ids": input_ids})[0]


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.directory, True))
        self.rng = np.random.default_rng(11)

    def test_float32_graph_is_clip_text_model(self):
        tensors = checkpoint(1)
        input_ids = self.rng.integers(0, 50, (2, 9)).astype(np.int64)
        model = run_generator(self.directory, tensors, "--weight-type", "float32")
        out = evaluate(model, input_ids)
        self.assertEqual(out.shape, (2, 9, 128))
        np.testing.assert_allclose(out, reference(tensors, input_ids), rtol=0, atol=2e-4)

    def test_int4_graph_reads_blocks_of_input_channels(self):
        tensors = checkpoint(2, width=192, layers=1)
        input_ids = self.rng.integers(0, 50, (3, 9)).astype(np.int64)
        model = run_generator(self.directory, tensors, "--batch", "3")
        out = evaluate(model, input_ids)
        np.testing.assert_allclose(out, reference(tensors, input_ids, int4=True), rtol=0, atol=2e-4)
        self.assertGreater(np.abs(out - reference(tensors, input_ids)).max(), 1e-3)

    def test_reader_keeps_only_float_tensors(self):
        path = self.directory / "w.safetensors"
        path.write_bytes(safetensors({
            "a": ("F16", [2], np.array([1.0, 2.0], "<f2").tobytes()),
            "text_model.embeddings.position_ids": ("I64", [1, 2], np.arange(2, dtype="<i8").tobytes()),
        }))
        tensors = generator.TextEncoderTensors(path)
        self.assertIn("a", tensors)
        self.assertNotIn("text_model.embeddings.position_ids", tensors)
        other = self.directory / "i32.safetensors"
        other.write_bytes(safetensors({"b": ("I32", [1], b"\0" * 4)}))
        with self.assertRaises(RuntimeError):
            generator.TextEncoderTensors(other)


class PromptTests(unittest.TestCase):
    def test_header_holds_utf16_units(self):
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "p.h"
            generator.write_prompt_header(header, "a café \U0001f600")
            text = header.read_text(encoding="utf-8")
        self.assertIn("#define SD_PROMPT_LENGTH 9", text)
        self.assertIn("static const uint16_t sd_prompt_units[9]", text)
        body = text.split("sd_prompt_units", 1)[1].split("{", 1)[1].split("}", 1)[0]
        units = [int(item.strip().rstrip("u"), 16) for item in body.split(",") if item.strip()]
        self.assertEqual(units, [0x61, 0x20, 0x63, 0x61, 0x66, 0xE9, 0x20, 0xD83D, 0xDE00])

    def test_default_prompt_and_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            run_generator(directory, checkpoint(3, layers=0), "--weight-type", "float32",
                          "--prompt-json", str(directory / "p.json"))
            prompts = json.loads((directory / "p.json").read_text(encoding="utf-8"))["prompts"]
        self.assertEqual(prompts, ["", "a photograph of an astronaut riding a horse"])


class ExampleTests(unittest.TestCase):
    def test_cmake_builds_the_host_with_the_clip_tokenizer(self):
        cmake = (ROOT / "examples/sd/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("set(UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE int4 CACHE STRING", cmake)
        self.assertIn("--weight-type ${UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE}", cmake)
        self.assertIn("SYMBOL clip_tokenizer", cmake)
        self.assertIn("udoncl_add_unity_library(sd-text-encoder", cmake)
        host = (ROOT / "examples/sd/sd_text_encoder.c").read_text(encoding="utf-8")
        for required in ('UDONCL_PROGRAM("sd_text_encoder")', "UDONCL_PUBLIC(long) cl_mem input_ids",
                         "UDONCL_PUBLIC(float) cl_mem hidden_states", "udontokenizersEncoderFinishPaddedRaw(",
                         "CLIP_TOKENIZER_PAD_TOKEN_ID", '"last_hidden_state"'):
            self.assertIn(required, host)


class FixtureTests(unittest.TestCase):
    EDITOR = ROOT / "unity/Packages/com.lemolatoon.udoncl/Editor"

    def test_gate_prepares_and_runs_the_fixture(self):
        controller = (self.EDITOR / "Examples/sd-text-encoder-test-controller.cs.txt").read_text(
            encoding="utf-8")
        for required in ("UdonclSdTextEncoderBinding binding", "StartInitialize(", "TryTokenize(",
                         "StartRun(", "TryReadTokenIds(", "StartReadHiddenStates(", "TryDispose(",
                         "UdonclSdTextEncoderBinding.HiddenStatesElementCount"):
            self.assertIn(required, controller)
        test = (self.EDITOR / "Examples/sd-text-encoder-lifecycle-test.cs.txt").read_text(encoding="utf-8")
        for required in ('"Assets/udoncl-generated/sd_text_encoder"',
                         "UDONCL_PUBLIC_SD_TEXT_ENCODER_UNITY_BUNDLE", "UDONCL_PUBLIC_SD_TEXT_ENCODER_ORACLE",
                         "IEnumerator GeneratedUSharpBindingEncodesTheFixedPrompt()", "ReadInt64Values()",
                         '"udoncl sd_text_encoder compare token_id_mismatches='):
            self.assertIn(required, test)
        self.assertNotIn("Unet", test + controller)
        self.assertIn('InternalsVisibleTo("Udoncl.SdTextEncoder.Focused.Tests")',
                      (self.EDITOR / "AssemblyInfo.cs").read_text(encoding="utf-8"))
        importer = (self.EDITOR / "UdonclPackagedExampleImporter.cs").read_text(encoding="utf-8")
        precommit = (ROOT / "scripts/precommit.py").read_text(encoding="utf-8")
        for text in (importer, precommit):
            self.assertIn("Prepare Public SD Text Encoder Validation", text)
        self.assertIn('manifest.program.name != "sd_text_encoder"', importer)
        self.assertIn("PublicSdTextEncoderLifecycleTests.", precommit)
        for name in ("test-controller", "lifecycle-test"):
            self.assertTrue((self.EDITOR / f"Examples/sd-text-encoder-{name}.cs.txt.meta").is_file())
        agents = " ".join((ROOT / "AGENTS.md").read_text(encoding="utf-8").split())
        self.assertIn("`sd-text-encoder` build targets", agents)
        self.assertIn("`sdtext` gates", agents)


class OracleTests(unittest.TestCase):
    def test_oracle_pads_token_ids_and_runs_the_graph(self):
        """The oracle tokenizes the prompts with the bundle's truncation and
        padding and records the IDs it ran the graph on."""
        import subprocess

        from tokenizers import Tokenizer, models, pre_tokenizers

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            vocabulary = {"<pad>": 0, "<unk>": 1, **{word: index + 2 for index, word in enumerate(
                ["a", "cat", "on", "the", "mat", "dog"])}}
            tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            bundle = directory / "tokenizer"
            bundle.mkdir()
            tokenizer.save(str(bundle / "tokenizer.json"))
            (bundle / "tokenizer_config.json").write_text(
                json.dumps({"model_max_length": 5, "pad_token": {"content": "<pad>"}}), encoding="utf-8")
            tensors = checkpoint(4, vocabulary=8, tokens=5, layers=1)
            run_generator(directory, tensors, "--weight-type", "float32", "--prompt", "a cat on the mat dog",
                          "--prompt-json", str(directory / "p.json"))
            subprocess.run(
                [sys.executable, ROOT / "tests/boundary/sd_text_encoder_oracle.py", directory / "m.onnx",
                 directory / "p.json", bundle, directory / "o"],
                check=True, capture_output=True,
            )
            oracle = json.loads((directory / "o/oracle.json").read_text(encoding="utf-8"))
            self.assertEqual(oracle["prompts"], ["", "a cat on the mat dog"])
            (ids,) = oracle["inputs"]
            self.assertEqual((ids["name"], ids["dtype"], ids["shape"]), ("input_ids", "int64", [2, 5]))
            self.assertEqual(ids["values"], [0, 0, 0, 0, 0, 2, 3, 4, 5, 6])
            out = np.fromfile(directory / "o/output-000.f32.bytes", dtype="<f4").reshape(2, 5, 128)
            want = reference(tensors, np.array(ids["values"]).reshape(2, 5))
            np.testing.assert_allclose(out, want, rtol=0, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
