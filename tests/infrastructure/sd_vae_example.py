"""Tests of examples/sd and its Unity gate that need no weights.

The Host's fixed latent (sd_latent.h), the raw latent of the oracle and the
README promise the same seeded stream; these pin its first values, the
agreement of the header and raw outputs, and the checkpoint reader's
contract. The gate tests check the ORT oracle (tests/unity/sd_vae_oracle.py) on a stand-in graph and that the Unity fixture uses the
generated binding and is prepared and run by scripts/precommit.py.
"""

from __future__ import annotations

import array
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples/sd"))
sys.path.insert(0, str(ROOT / "runtime/onnx"))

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


class QuantizationTests(unittest.TestCase):
    def test_channels_of_the_leading_axis(self):
        raw = array.array("f", [0.5, -1.0, 0.25, 2.0, 0.0, -0.5]).tobytes()
        values, scales = generator.quantized_channels(raw, 2, True)
        self.assertEqual(array.array("f", scales).tolist(), [array.array("f", [1 / 127])[0],
                                                             array.array("f", [2 / 127])[0]])
        self.assertEqual(array.array("b", values).tolist(), [64, -127, 32, 127, 0, -32])

    def test_channels_of_the_trailing_axis(self):
        # [[0.5, 2.0], [-1.0, 0.0], [0.25, -0.5]]: one scale per column.
        raw = array.array("f", [0.5, 2.0, -1.0, 0.0, 0.25, -0.5]).tobytes()
        values, scales = generator.quantized_channels(raw, 2, False)
        self.assertEqual(array.array("b", values).tolist(), [64, 127, -127, 0, 32, -32])

    def test_zero_channel_has_zero_values(self):
        raw = array.array("f", [0.0, 0.0, 1.0, -1.0]).tobytes()
        values, scales = generator.quantized_channels(raw, 2, True)
        self.assertEqual(array.array("b", values).tolist(), [0, 0, 127, -127])
        self.assertEqual(array.array("f", scales)[0], 0.0)

    def test_round_half_to_even(self):
        # The largest magnitude 127 makes the scale 1: 2.5 rounds to 2, 3.5 to 4.
        raw = array.array("f", [127.0, 2.5, 3.5, -2.5]).tobytes()
        values, _ = generator.quantized_channels(raw, 1, True)
        self.assertEqual(array.array("b", values).tolist(), [127, 2, 4, -2])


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


class UnetGeneratorTests(unittest.TestCase):
    def test_fixed_inputs_continue_the_latent_stream(self):
        import numpy as np
        import generate_unet_onnx as unet

        sample, timestep, context = unet.fixed_inputs(8, 2)
        stream = np.asarray(generator.fixed_latent(2 * 4 * 64 + 2 * 77 * 768), np.float32)
        self.assertEqual(sample.tobytes(), stream[:512].tobytes())
        self.assertEqual(timestep.tolist(), [981.0])
        self.assertEqual(context.shape, (2, 77, 768))
        self.assertEqual(context.tobytes(), (stream[512:] * np.float32(0.5)).tobytes())

    def test_header_matches_the_raw_inputs(self):
        import numpy as np
        import generate_unet_onnx as unet

        sample, timestep, context = unet.fixed_inputs(8, 1)
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "inputs.h"
            unet.write_header(header, sample, timestep, context)
            text = header.read_text(encoding="utf-8")
            self.assertIn(f"#define SD_UNET_SAMPLE_WORDS {sample.size}\n", text)
            self.assertIn(f"#define SD_UNET_CONTEXT_WORDS {context.size}\n", text)
            self.assertIn("sd_unet_timestep_word = 0x44754000u;", text)
            body = text.split("sd_unet_sample_words", 1)[1].split("{", 1)[1].split("}", 1)[0]
            words = [int(item.strip().rstrip("u"), 16) for item in body.split(",") if item.strip()]
            self.assertEqual(np.array(words, "<u4").tobytes(), sample.astype("<f4").tobytes())

    def test_fp16_reader(self):
        import numpy as np
        import generate_unet_onnx as unet

        values = np.array([1.5, -2.0, 0.25], "<f2")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "w.safetensors"
            path.write_bytes(safetensors({"w": ("F16", [3], values.tobytes())}))
            shape, raw = unet.read_safetensors(path)["w"]
            self.assertEqual(shape, (3,))
            self.assertEqual(np.frombuffer(raw, "<f4").tolist(), [1.5, -2.0, 0.25])


    def test_streamed_model_matches_model_proto(self):
        import generate_unet_onnx as unet
        from generate_vae_onnx import graph_proto, model_proto, node_proto, raw_tensor, value_info_proto

        nodes = [node_proto("Identity", ["sample"], ["out"], "out")]
        initializers = [raw_tensor("w", [300], bytes(1200)), raw_tensor("v", [2], bytes(8))]
        inputs = [value_info_proto("sample", [2, 4, 8, 8])]
        outputs = [value_info_proto("out", [2, 4, 8, 8])]
        want = model_proto(graph_proto("sd15_unet", nodes, initializers, inputs, outputs), opset=17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.onnx"
            unet.write_model(path, nodes, initializers, inputs, outputs)
            self.assertEqual(path.read_bytes(), want)

    def int4_model(self, name, shape, values, axis):
        """The generator's int4 weight `name` alone, as an opset 21 model
        whose output is its DequantizeLinear."""
        import numpy as np
        import generate_unet_onnx as unet
        from generate_vae_onnx import node_proto, value_info_proto

        model = unet.UNet({}, "int4", 1)
        output = model.dequantized(name, list(shape), np.asarray(values, "<f4").tobytes(), axis)
        model.nodes.append(node_proto("Identity", [output], ["out"], "out"))
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, True)
        path = Path(directory) / "m.onnx"
        unet.write_model(path, model.nodes, model.initializers, [], [value_info_proto("out", list(shape))],
                         opset=21)
        return path

    def test_int4_blocks_follow_the_input_channels(self):
        import numpy as np
        import onnxruntime

        # A convolution weight [out 2, in 40, 1, 1]: blocks of 32 input
        # channels, the second block padded; one value per block rounds half
        # to even and one is the block's maximum.
        rng = np.random.default_rng(3)
        values = rng.uniform(-1, 1, (2, 40, 1, 1)).astype("<f4")
        values[0, 0, 0, 0] = 1.0
        values[0, 1, 0, 0] = 2.5 / 7  # 2.5 steps of scale 1/7
        path = self.int4_model("down.0.weight", values.shape, values, 0)
        got = onnxruntime.InferenceSession(str(path)).run(None, {})[0]
        moved = values.reshape(2, 40).astype(np.float64)
        want = np.zeros_like(moved)
        for row in range(2):
            for start in range(0, 40, 32):
                block = moved[row, start : start + 32]
                scale = np.float32(np.abs(block).max() / 7.0)
                want[row, start : start + 32] = np.clip(np.rint(block / np.float64(scale)), -8, 7) * scale
        self.assertEqual(got.shape, values.shape)
        np.testing.assert_allclose(got.reshape(2, 40), want, rtol=0, atol=1e-7)
        self.assertAlmostEqual(float(got[0, 1, 0, 0]), 2 / 7, places=6)

    def test_int4_keeps_conv_in_int8(self):
        import onnx

        path = self.int4_model("conv_in.weight", (2, 4, 1, 1), [0.5] * 8, 0)
        types = {item.name: item.data_type for item in onnx.load(str(path)).graph.initializer}
        self.assertEqual(types["conv_in.weight.quantized"], onnx.TensorProto.INT8)


class NativeDeviceTests(unittest.TestCase):
    """Large SD runs take the hardware D3D11 adapter and never WARP."""

    def test_hardware_unless_an_adapter_is_named(self):
        from scripts.native_aot import hardware_device

        self.assertEqual(hardware_device({}, "win32"), "hardware")
        self.assertEqual(hardware_device({"UDONCL_NATIVE_D3D11_DEVICE": "hardware"}, "win32"), "hardware")
        self.assertEqual(
            hardware_device({"UDONCL_NATIVE_D3D11_DEVICE": "hardware:RTX 4070"}, "win32"), "hardware:RTX 4070"
        )

    def test_warp_and_other_values_are_refused(self):
        from scripts.native_aot import hardware_device

        for value in ("warp", "hardware:", "software", "Hardware"):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "needs the hardware adapter"):
                hardware_device({"UDONCL_NATIVE_D3D11_DEVICE": value}, "win32")
        with self.assertRaisesRegex(RuntimeError, "D3D11 hardware renderer"):
            hardware_device({}, "linux")

    @unittest.skipUnless(sys.platform == "win32", "the D3D11 renderer is Windows-only")
    def test_native_aot_passes_the_device_to_its_runs(self):
        from scripts.native_aot import NativeAOT

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "CMakeCache.txt").touch()
            native = NativeAOT(directory, 10, device="hardware:RTX")
            result = native.run([sys.executable, "-c",
                                 "import os; print(os.environ['UDONCL_NATIVE_D3D11_DEVICE'])"])
            self.assertEqual(result.stdout.strip(), "hardware:RTX")

    def test_runner_refuses_unsupported_renderer_before_compiling(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, ROOT / "examples/sd/run_native.py", Path(directory) / "missing.onnx",
                 "--build-dir", Path(directory) / "no-build", "--output", Path(directory) / "out",
                 "--reference", Path(directory) / "missing.npy"],
                capture_output=True, text=True, env={**os.environ, "UDONCL_NATIVE_D3D11_DEVICE": "warp"},
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            expected = (
                "WARP cannot finish it" if sys.platform == "win32"
                else "needs the Windows D3D11 hardware renderer"
            )
            self.assertIn(expected, result.stderr)
            self.assertFalse((Path(directory) / "no-build").exists())
            self.assertFalse((Path(directory) / "out").exists())

class GateTests(unittest.TestCase):
    EDITOR = ROOT / "unity/Packages/com.lemolatoon.udoncl/Editor"

    def test_oracle_decodes_the_raw_latent(self):
        import numpy as np
        from onnx_builder import graph_proto, model_proto, node_proto, value_info_proto

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            # An Identity stand-in for the decoder checks the plumbing.
            graph = graph_proto(
                "stand_in",
                [node_proto("Identity", ["latent"], ["sample"], "sample")],
                [],
                [value_info_proto("latent", [1, 4, 2, 2])],
                [value_info_proto("sample", [1, 4, 2, 2])],
            )
            (directory / "m.onnx").write_bytes(model_proto(graph, opset=17))
            latent = generator.fixed_latent(16)
            generator.write_latent(latent, 2, raw=directory / "l.bin")
            subprocess.run(
                [sys.executable, ROOT / "tests/unity/sd_vae_oracle.py",
                 directory / "m.onnx", directory / "l.bin", directory / "o"],
                check=True, capture_output=True,
            )
            oracle = json.loads((directory / "o/oracle.json").read_text(encoding="utf-8"))
            self.assertEqual(oracle["schema"], "udoncl.onnx-oracle.v1")
            self.assertEqual(oracle["latent_side"], 2)
            self.assertEqual([item["name"] for item in oracle["inputs"]], ["latent"])
            self.assertEqual(oracle["inputs"][0]["values"], latent.tolist())
            self.assertEqual([item["name"] for item in oracle["outputs"]], ["sample"])
            sample = np.fromfile(directory / "o/output-000.f32.bytes", dtype="<f4")
            self.assertEqual(sample.tobytes(), latent.tobytes())

    def test_controller_uses_the_generated_binding(self):
        source = (self.EDITOR / "Examples/sd-vae-test-controller.cs.txt").read_text(encoding="utf-8")
        self.assertIn("public sealed class UdonclSdVaeTestController", source)
        for required in (
            "UdonclSdVaeBinding binding", "StartInitialize(", "GetInitializeStatus(",
            "TryGetInitializeResult(", "StartRun(", "GetRunStatus(", "TryGetRunResult(",
            "StartReadSample(", "GetLastReadbackStatus(", "TryDispose(",
            "UdonclSdVaeBinding.SampleElementCount",
        ):
            self.assertIn(required, source)
        # The Host writes the fixed latent itself.
        self.assertNotIn("TryWriteLatent", source)

    def test_gate_prepares_and_runs_the_fixture(self):
        test = (self.EDITOR / "Examples/sd-vae-lifecycle-test.cs.txt").read_text(encoding="utf-8")
        for required in (
            '"Assets/udoncl-generated/sd_vae"', '"UdonclSdVaeBinding"',
            "UDONCL_PUBLIC_SD_VAE_UNITY_BUNDLE", "UDONCL_PUBLIC_SD_VAE_ORACLE",
            "IEnumerator GeneratedUSharpBindingDecodesTheFixedLatent()",
            '"udoncl sd_vae compare output=sample max_abs_error=',
            "oracle.RequireFloat32Close(0, actual, AbsoluteTolerance, RelativeTolerance)",
        ):
            self.assertIn(required, test)
        self.assertIn('InternalsVisibleTo("Udoncl.SdVae.Focused.Tests")',
                      (self.EDITOR / "AssemblyInfo.cs").read_text(encoding="utf-8"))
        importer = (self.EDITOR / "UdonclPackagedExampleImporter.cs").read_text(encoding="utf-8")
        precommit = (ROOT / "scripts/precommit.py").read_text(encoding="utf-8")
        for text in (importer, precommit):
            self.assertIn("Prepare Public SD VAE Validation", text)
        self.assertIn('"/Udoncl.SdVae.Focused.Tests.asmdef"', importer)
        self.assertIn('manifest.program.name != "sd_vae"', importer)
        self.assertIn('"Udoncl.SdVae.Focused.Tests"', precommit)
        self.assertIn("PublicSdVaeLifecycleTests.", precommit)
        self.assertIn("UDONCL_PUBLIC_SD_VAE_UNITY_BUNDLE", precommit)
        for name in ("test-controller", "lifecycle-test"):
            self.assertTrue((self.EDITOR / f"Examples/sd-vae-{name}.cs.txt.meta").is_file())
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import precommit as module
        finally:
            sys.path.pop(0)
        import inspect

        parameters = inspect.signature(module.run_unity_mcp_gate).parameters
        self.assertIn("sd_vae_artifact", parameters)
        self.assertIn("sd_vae_oracle", parameters)


class UnetGateTests(unittest.TestCase):
    EDITOR = ROOT / "unity/Packages/com.lemolatoon.udoncl/Editor"

    def test_oracle_reads_the_raw_inputs(self):
        import numpy as np
        from onnx_builder import graph_proto, model_proto, node_proto, value_info_proto

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            # A stand-in step: out = sample + timestep.
            graph = graph_proto(
                "stand_in",
                [node_proto("Add", ["sample", "timestep"], ["out"], "out")],
                [],
                [value_info_proto("sample", [2, 4, 1, 1]), value_info_proto("timestep", [1]),
                 value_info_proto("encoder_hidden_states", [2, 77, 768])],
                [value_info_proto("out", [2, 4, 1, 1])],
            )
            (directory / "m.onnx").write_bytes(model_proto(graph, opset=17))
            rng = np.random.default_rng(3)
            arrays = {"sample": rng.standard_normal(8).astype("<f4"), "timestep": np.array([981.0], "<f4"),
                      "context": rng.standard_normal(2 * 77 * 768).astype("<f4")}
            for name, array in arrays.items():
                (directory / f"in.{name}.bin").write_bytes(array.tobytes())
            subprocess.run(
                [sys.executable, ROOT / "tests/unity/sd_unet_oracle.py", directory / "m.onnx",
                 str(directory / "in"), directory / "o"],
                check=True, capture_output=True,
            )
            oracle = json.loads((directory / "o/oracle.json").read_text(encoding="utf-8"))
            self.assertEqual([item["name"] for item in oracle["inputs"]],
                             ["sample", "timestep", "encoder_hidden_states"])
            out = np.fromfile(directory / "o/output-000.f32.bytes", dtype="<f4")
            self.assertEqual(out.tobytes(), (arrays["sample"] + np.float32(981.0)).tobytes())


    def test_unet_weights_are_int4_by_default(self):
        cmake = (ROOT / "examples/sd/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("set(UDONCL_SD_UNET_WEIGHT_TYPE int4 CACHE STRING", cmake)
        self.assertIn("--weight-type ${UDONCL_SD_UNET_WEIGHT_TYPE}", cmake)

    def test_oracle_keeps_the_int4_arithmetic(self):
        """ONNX Runtime's default optimizations turn an int4 DequantizeLinear
        and MatMul into MatMulNBits with lower-precision activations; the
        oracle computes the graph as written."""
        import numpy as np
        import generate_unet_onnx as unet
        from generate_vae_onnx import bytes_field, node_proto, packed_ints_field, value_info_proto, varint_field

        def int64_tensor(name, values):
            raw = np.array(values, "<i8").tobytes()
            return packed_ints_field(1, [len(values)]) + varint_field(2, 7) + bytes_field(8, name) + bytes_field(9, raw)

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rng = np.random.default_rng(5)
            weight = rng.uniform(-1, 1, (32, 32)).astype("<f4")
            model = unet.UNet({}, "int4", 2)
            dequantized = model.dequantized("proj.weight", [32, 32], weight.tobytes(), 1)
            model.initializers += [int64_tensor("rows", [2, 32]), int64_tensor("back", [2, 32, 1, 1])]
            model.nodes += [
                node_proto("Reshape", ["sample", "rows"], ["flat"], "flat"),
                node_proto("MatMul", ["flat", dequantized], ["product"], "product"),
                node_proto("Reshape", ["product", "back"], ["out"], "out"),
            ]
            unet.write_model(
                directory / "m.onnx", model.nodes, model.initializers,
                [value_info_proto("sample", [2, 32, 1, 1]), value_info_proto("timestep", [1]),
                 value_info_proto("encoder_hidden_states", [2, 77, 768])],
                [value_info_proto("out", [2, 32, 1, 1])], opset=21,
            )
            sample = rng.standard_normal(64).astype("<f4")
            (directory / "in.sample.bin").write_bytes(sample.tobytes())
            (directory / "in.timestep.bin").write_bytes(np.array([981.0], "<f4").tobytes())
            (directory / "in.context.bin").write_bytes(np.zeros(2 * 77 * 768, "<f4").tobytes())
            subprocess.run(
                [sys.executable, ROOT / "tests/unity/sd_unet_oracle.py", directory / "m.onnx",
                 str(directory / "in"), directory / "o"],
                check=True, capture_output=True,
            )
            out = np.fromfile(directory / "o/output-000.f32.bytes", dtype="<f4").reshape(2, 32)
            blocks = weight.astype(np.float64)
            scale = (np.abs(blocks).max(axis=0) / 7.0).astype(np.float32)
            exact = np.clip(np.rint(blocks / scale.astype(np.float64)), -8, 7) * scale
            want = sample.reshape(2, 32).astype(np.float64) @ exact
            np.testing.assert_allclose(out, want, rtol=0, atol=1e-5)

    def test_gate_prepares_and_runs_the_fixture(self):
        controller = (self.EDITOR / "Examples/sd-unet-test-controller.cs.txt").read_text(encoding="utf-8")
        for required in ("UdonclSdUnetBinding binding", "StartInitialize(", "StartRun(",
                         "StartReadNoise(", "TryDispose(", "UdonclSdUnetBinding.NoiseElementCount"):
            self.assertIn(required, controller)
        test = (self.EDITOR / "Examples/sd-unet-lifecycle-test.cs.txt").read_text(encoding="utf-8")
        for required in ('"Assets/udoncl-generated/sd_unet"', "UDONCL_PUBLIC_SD_UNET_UNITY_BUNDLE",
                         "UDONCL_PUBLIC_SD_UNET_ORACLE", "IEnumerator GeneratedUSharpBindingPredictsTheFixedNoise()",
                         '"udoncl sd_unet compare output=out max_abs_error='):
            self.assertIn(required, test)
        self.assertNotIn("Vae", test + controller)
        self.assertIn('InternalsVisibleTo("Udoncl.SdUnet.Focused.Tests")',
                      (self.EDITOR / "AssemblyInfo.cs").read_text(encoding="utf-8"))
        importer = (self.EDITOR / "UdonclPackagedExampleImporter.cs").read_text(encoding="utf-8")
        precommit = (ROOT / "scripts/precommit.py").read_text(encoding="utf-8")
        for text in (importer, precommit):
            self.assertIn("Prepare Public SD UNet Validation", text)
        self.assertIn('manifest.program.name != "sd_unet"', importer)
        self.assertIn("PublicSdUnetLifecycleTests.", precommit)
        for name in ("test-controller", "lifecycle-test"):
            self.assertTrue((self.EDITOR / f"Examples/sd-unet-{name}.cs.txt.meta").is_file())


if __name__ == "__main__":
    unittest.main()
