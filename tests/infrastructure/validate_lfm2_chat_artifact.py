"""Unit tests of scripts/validate_lfm2_chat_artifact.py on synthetic
manifests of the examples/lfm2-chat artifact."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(sys.argv[1]).resolve()
SPEC = importlib.util.spec_from_file_location(
    "validate_lfm2_chat_artifact",
    ROOT / "scripts/validate_lfm2_chat_artifact.py",
)
VALIDATOR = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(VALIDATOR)

CAPACITY = 32768
ATTENTION_LAYERS = (2, 5, 8, 10, 12, 14)


def tensor(index, name, data_type, dimensions, logical_bytes, bounds=None):
    entry = {
        "index": index, "name": name, "data_type": data_type,
        "dimensions": dimensions, "logical_bytes": logical_bytes,
        "capacity_bytes": logical_bytes,
    }
    if bounds is not None:
        entry["dimension_bounds"] = bounds
        entry["dimension_names"] = [
            "past_sequence_length" if bound else "" for bound in bounds
        ]
    return entry


def manifest(capacity=CAPACITY):
    inputs = [
        tensor(0, "input_ids", "int64", [1, 1], 8),
        tensor(1, "attention_mask", "int64", [1, -1], 8 * capacity, [0, capacity]),
        tensor(2, "position_ids", "int64", [1, 1], 8),
    ]
    outputs = [tensor(0, "logits", "float32", [1, 1, 65536], 262144)]
    outputs[0]["capacity_bytes"] = 524288
    concats = []
    for layer in range(16):
        if layer in ATTENTION_LAYERS:
            for kind in ("key", "value"):
                concats.append({"input": len(inputs), "output": len(outputs), "axis": 2})
                inputs.append(tensor(
                    len(inputs), f"past_key_values.{layer}.{kind}", "float32",
                    [1, 8, -1, 64], 32 * (capacity - 1) * 64, [0, 0, capacity - 1, 0]))
                outputs.append(tensor(
                    len(outputs), f"present.{layer}.{kind}", "float32",
                    [1, 8, -1, 64], 32 * capacity * 64, [0, 0, capacity, 0]))
        else:
            inputs.append(tensor(len(inputs), f"past_conv.{layer}", "float32",
                                 [1, 2048, 3], 24576))
            outputs.append(tensor(len(outputs), f"present_conv.{layer}", "float32",
                                  [1, 2048, 3], 24576))
    exports = []
    for public_name, (symbol, kinds, is_async) in VALIDATOR.EXPORTS.items():
        entry = {
            "public_name": public_name, "c_symbol": symbol, "async": is_async,
            "parameters": [{"index": index, "kind": kind}
                           for index, kind in enumerate(kinds)],
            "result": {"kind": "i32"},
        }
        if public_name in VALIDATOR.ALLOWED_WHILE_BUSY:
            entry["allowed_while_busy"] = True
        exports.append(entry)
    return {
        "program": {"name": "lfm2_chat",
                    "binding_class": "UdonclLfm2ChatBinding",
                    "binding_source": "binding.cs",
                    "texel_format": "rgba32_float"},
        "exports": exports,
        "onnx_binding": {"inputs": inputs, "outputs": outputs, "in_place_concats": concats},
        "device": {
            "buffers": [{"name": f"buffer{index}"} for index in range(48)],
            "kernels": [
                {"id": 247, "name": "udonaten_argmax_reduce"},
                {"id": 1024, "name": "lfm2_argmax", "global_size": [1, 1, 1],
                 "args": [{"kind": "buffer", "required_bytes": 262144},
                          {"kind": "buffer", "required_bytes": 4}]},
            ],
        },
    }


BINDING = "\n".join(
    f"public int {method}" for method in VALIDATOR.BINDING_METHODS
) + "\n"


class Lfm2ChatArtifactValidatorTests(unittest.TestCase):
    def validate(self, data, binding=BINDING, capacity=CAPACITY, **options):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory)
            (artifact / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
            (artifact / "binding.cs").write_text(binding, encoding="utf-8")
            return VALIDATOR.validate_artifact(artifact, capacity, **options)

    def rejects(self, mutate, message, binding=BINDING):
        data = copy.deepcopy(manifest())
        mutate(data)
        with self.assertRaisesRegex(ValueError, message):
            self.validate(data, binding)

    def test_accepts_the_example_artifact(self):
        summary = self.validate(manifest())
        self.assertEqual(summary["inputs"], 25)
        self.assertEqual(summary["outputs"], 23)
        self.assertEqual(summary["argmax_id"], 1024)

    def test_triton_gate_requires_the_triton_argmax(self):
        data = manifest()
        with self.assertRaisesRegex(ValueError, "lfm2_argmax_triton"):
            self.validate(data, triton_argmax=True)
        argmax = data["device"]["kernels"][1]
        argmax["name"] = "lfm2_argmax_triton"
        self.assertEqual(self.validate(data, triton_argmax=True)["argmax_id"], 1024)

    def test_triton_rms_norm_gate_requires_both_stages_and_their_abi(self):
        data = manifest()
        kernels = data["device"]["kernels"]
        with self.assertRaisesRegex(ValueError, "rms_norm_square_sum"):
            self.validate(data, triton_rms_norm=True)
        kernels.append({
            "id": 4096, "name": "rms_norm_square_sum", "global_size": [32, 1, 1],
            "args": [{"kind": "buffer", "required_bytes": 8192},
                     {"kind": "buffer", "required_bytes": 128}],
        })
        with self.assertRaisesRegex(ValueError, "rms_norm_weighted"):
            self.validate(data, triton_rms_norm=True)
        kernels.append({
            "id": 4097, "name": "rms_norm_weighted", "global_size": [2048, 1, 1],
            "args": [{"kind": "buffer", "required_bytes": size}
                     for size in (8192, 128, 8192, 8192)] + [{"kind": "f32"}],
        })
        self.validate(data, triton_rms_norm=True)
        kernels[-1]["args"][-1]["kind"] = "i32"
        with self.assertRaisesRegex(ValueError, "rms_norm_weighted: invalid arguments"):
            self.validate(data, triton_rms_norm=True)

    def test_has_the_tinyllama_chat_exports(self):
        tinyllama = importlib.util.spec_from_file_location(
            "validate_tinyllama_chat_artifact",
            ROOT / "scripts/validate_tinyllama_chat_artifact.py",
        )
        module = importlib.util.module_from_spec(tinyllama)
        tinyllama.loader.exec_module(module)
        self.assertEqual(VALIDATOR.EXPORTS, module.EXPORTS)
        self.assertEqual(VALIDATOR.ALLOWED_WHILE_BUSY, module.ALLOWED_WHILE_BUSY)
        self.assertEqual(VALIDATOR.BINDING_METHODS, module.BINDING_METHODS)

    def test_capacity_is_the_bound_of_the_past(self):
        self.validate(manifest(512), capacity=512)
        with self.assertRaisesRegex(ValueError, "attention_mask"):
            self.validate(manifest(512))

    def test_rejects_another_program(self):
        self.rejects(lambda data: data["program"].update(name="tinyllama_chat"),
                     "unexpected program")
        self.rejects(lambda data: data["program"].update(binding_class="UdonclTinyllamaChatBinding"),
                     "binding class")

    def test_requires_float_texels(self):
        self.rejects(lambda data: data["program"].update(texel_format="rgba8_unorm"),
                     "rgba32_float")

    def test_rejects_an_extra_or_missing_export(self):
        self.rejects(lambda data: data["exports"].pop(), "unexpected public API")

    def test_only_read_streamed_text_runs_while_busy(self):
        def busy(data):
            for item in data["exports"]:
                item["allowed_while_busy"] = True
        self.rejects(busy, "invalid busy contract")

    def test_requires_the_layer_layout(self):
        def swap(data):
            inputs = data["onnx_binding"]["inputs"]
            inputs[3]["name"] = "past_key_values.0.key"
        self.rejects(swap, "past_conv.0")

        def short_conv(data):
            data["onnx_binding"]["outputs"][1]["dimensions"] = [1, 2048, 2]
        self.rejects(short_conv, "present_conv.0: invalid dimensions")

    def test_requires_in_place_concat(self):
        self.rejects(lambda data: data["onnx_binding"].update(in_place_concats=[]),
                     "in-place Concat")

    def test_rejects_public_buffers(self):
        self.rejects(lambda data: data["device"]["buffers"][0].update(public_access="read"),
                     "no public buffers")

    def test_requires_the_user_argmax_kernel(self):
        self.rejects(lambda data: data["device"]["kernels"].pop(), "lfm2_argmax")
        self.rejects(lambda data: data["device"]["kernels"][1].update(id=248),
                     "not a user kernel id")
        self.rejects(lambda data: data["device"]["kernels"][1].update(global_size=[32, 1, 1]),
                     "invalid NDRange")

    def test_requires_the_binding_api(self):
        with self.assertRaisesRegex(ValueError, "TryBeginMessage"):
            self.validate(manifest(), BINDING.replace("TryBeginMessage", "TryBegin"))
        with self.assertRaisesRegex(ValueError, "StartRun"):
            self.validate(manifest(), BINDING + "public int StartRun()\n")

    def test_controller_uses_only_the_generated_chat_api(self):
        editor = ROOT / "unity/Packages/com.lemolatoon.udoncl/Editor"
        source = (editor / "Examples/lfm2-chat-test-controller.cs.txt").read_text(
            encoding="utf-8")
        self.assertIn("public sealed class UdonclLfm2ChatTestController", source)
        self.assertNotIn("Tinyllama", source)
        for required in (
            "UdonclLfm2ChatBinding binding",
            "StartInitialize(", "TryBeginMessage(", "TryContinueMessage(",
            "StartGenerate(", "TryReadStreamedText(", "TryReadGeneratedTokens(",
            "TryDispose(", "GetLastAsyncDiagnostic(",
            # The conversation sync between the turns.
            "TryReadConversationTokens(", "StartRestoreConversation(",
            "GetRestoreConversationStatus(", "TryGetRestoreConversationResult(",
        ):
            self.assertIn(required, source)
        test = (editor / "Examples/lfm2-chat-lifecycle-test.cs.txt").read_text(encoding="utf-8")
        self.assertIn('"Assets/udoncl-generated/lfm2_chat"', test)
        self.assertIn('"UdonclLfm2ChatBinding"', test)
        self.assertIn("UDONCL_PUBLIC_LFM2_CHAT_UNITY_BUNDLE", test)
        self.assertIn("UDONCL_PUBLIC_LFM2_CHAT_ORACLE", test)
        self.assertIn('"udoncl.lfm2-chat-oracle.v1"', test)
        # The capacity and <|im_end|> of the LFM2 chat example.
        self.assertIn("HistoryCapacity = 32768;", test)
        self.assertIn("EosToken = 7;", test)
        self.assertIn('"committed history: "', test)
        self.assertIn('"historyRestored"', test)
        self.assertIn('"udoncl lfm2_chat result "', test)
        self.assertIn("IEnumerator GeneratedUSharpBindingChatsAndMatchesOracleTokens()", test)
        # The focused test assembly reads Editor internals, and the gate
        # prepares and runs it.
        self.assertIn('InternalsVisibleTo("Udoncl.Lfm2.Chat.Focused.Tests")',
                      (editor / "AssemblyInfo.cs").read_text(encoding="utf-8"))
        importer = (editor / "UdonclPackagedExampleImporter.cs").read_text(encoding="utf-8")
        precommit = (ROOT / "scripts/precommit.py").read_text(encoding="utf-8")
        for text in (importer, precommit):
            self.assertIn("Prepare Public LFM2 Chat Validation", text)
        self.assertIn('"/Udoncl.Lfm2.Chat.Focused.Tests.asmdef"', importer)
        self.assertIn('"LFM2 Chat"', importer)
        self.assertIn('"Udoncl.Lfm2.Chat.Focused.Tests"', precommit)
        self.assertIn("PublicLfm2ChatLifecycleTests.", precommit)
        self.assertIn("UDONCL_PUBLIC_LFM2_CHAT_UNITY_BUNDLE", precommit)
        for name in ("test-controller", "lifecycle-test"):
            self.assertTrue((editor / f"Examples/lfm2-chat-{name}.cs.txt.meta").is_file())

    def test_precommit_runs_the_lfm2_chat_gate(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import precommit
        finally:
            sys.path.pop(0)
        import inspect
        parameters = inspect.signature(precommit.run_unity_mcp_gate).parameters
        self.assertIn("lfm2_chat_artifact", parameters)
        self.assertIn("lfm2_chat_oracle", parameters)

    def test_sample_stub_declares_the_generated_api(self):
        # The Editor gate compiles the LFM2 Chat Package Sample against this
        # stand-in when the real artifact is absent.
        package = ROOT / "unity/Packages/com.lemolatoon.udoncl"
        stub = (package / "Tests/Editor/Fixtures/lfm2-chat-binding.cs.txt").read_text(
            encoding="utf-8")
        self.assertTrue((package / "Tests/Editor/Fixtures/lfm2-chat-binding.cs.txt.meta").is_file())
        self.assertIn("namespace Lemolatoon.Udoncl.Generated", stub)
        self.assertIn("public sealed class UdonclLfm2ChatBinding ", stub)
        for method in VALIDATOR.BINDING_METHODS:
            self.assertIn(method, stub)
        importer = (package / "Editor/UdonclPackagedExampleImporter.cs").read_text(
            encoding="utf-8")
        self.assertIn('"lfm2-chat-binding.cs.txt"', importer)
        self.assertIn('"Assets/udoncl-generated/lfm2_chat"', importer)
        compilation = (package / "Tests/Editor/PackageSampleCompilationTests.cs").read_text(
            encoding="utf-8")
        self.assertIn('[TestCase("Lfm2Chat")]', compilation)
        self.assertIn('"UdonclLfm2ChatBinding"', compilation)

    def test_sample_shares_the_conversation(self):
        package = ROOT / "unity/Packages/com.lemolatoon.udoncl"
        sample_root = package / "Samples~/LFM2 Chat"
        for name in ("Lfm2Chat.cs", "README.md"):
            self.assertTrue((sample_root / f"{name}.meta").is_file(), name)
        self.assertTrue((package / "Samples~/LFM2 Chat.meta").is_file())
        manifest = json.loads((package / "package.json").read_text(encoding="utf-8"))
        self.assertIn("Samples~/LFM2 Chat", [item["path"] for item in manifest["samples"]])
        sample = (sample_root / "Lfm2Chat.cs").read_text(encoding="utf-8")
        self.assertIn("public class Lfm2Chat : UdonSharpBehaviour", sample)
        self.assertIn("private UdonclLfm2ChatBinding binding;", sample)
        # The capacity of the artifact the sample syncs.
        self.assertIn("private const int Capacity = 32768;", sample)
        for required in ("OnEnable()", "OnDisable()", "Interact()", "TryDispose(",
                         "TryBeginMessage(", "TryContinueMessage(", "StartGenerate(",
                         "TryReadStreamedText("):
            self.assertIn(required, sample)
        # The same sync flow as the TinyLlama Chat sample: the sender restores
        # the synced history, generates, and syncs the new history and log.
        self.assertEqual(sample.count("[UdonSynced]"), 3)
        for required in ("[UdonBehaviourSyncMode(BehaviourSyncMode.Manual)]",
                         "private int[] conversationTokens", "private string conversationLog",
                         "private bool busy",
                         "Networking.SetOwner(", "StartRestoreConversation(",
                         "TryReadConversationTokens(", "RequestSerialization()",
                         "OnDeserialization()", "OnOwnershipTransferred(",
                         "public void Clear()"):
            self.assertIn(required, sample)
        # One serialization stays within VRChat's Manual sync limit: the
        # tokens always go complete, the oldest log text is dropped.
        for required in ("SerializationLimitBytes = 280496", "TokenBytes = 4",
                         "LogBytesPerUnit = 3",
                         "conversationLog = FitLog(conversationLog + Turn(), count);",
                         "OnPostSerialization("):
            self.assertIn(required, sample)
        readme = (sample_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("Real multi-player sync is checked by hand only", readme)
        self.assertIn("280,496", readme)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
