import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "compile_tokenizer_tables",
    ROOT / "scripts" / "compile_tokenizer_tables.py",
)
COMPILER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPILER)


def write_bundle(
    root: Path,
    *,
    normalizer=None,
    chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    added_token_overrides=None,
) -> None:
    byte_vocab = {f"<0x{value:02X}>": value + 3 for value in range(256)}
    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        **byte_vocab,
        "▁": 259,
        "a": 260,
        "b": 261,
        "ab": 262,
        "▁ab": 263,
    }
    if normalizer is None:
        normalizer = {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {
                    "type": "Replace",
                    "pattern": {"String": " "},
                    "content": "▁",
                },
            ],
        }
    tokenizer = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True, **(added_token_overrides or {})},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
        "normalizer": normalizer,
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}
            },
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": "▁", "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "vocab": vocab,
            "merges": ["a b", "▁ ab"],
        },
    }
    root.mkdir(parents=True)
    (root / "tokenizer.json").write_text(
        json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8"
    )
    (root / "tokenizer.model").write_bytes(b"synthetic sentencepiece model")
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": True,
                "add_eos_token": False,
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "chat_template": chat_template,
            }
        ),
        encoding="utf-8",
    )
    (root / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}),
        encoding="utf-8",
    )


def byte_level_alphabet() -> list[str]:
    """GPT-2 bytes_to_unicode: byte b maps to the returned character [b]."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    characters = {}
    extra = 0
    for value in range(256):
        if value in printable:
            characters[value] = chr(value)
        else:
            characters[value] = chr(256 + extra)
            extra += 1
    return [characters[value] for value in range(256)]


BYTE_LEVEL_SPLIT = {
    "type": "Split",
    "pattern": {"Regex": COMPILER.BYTE_LEVEL_SPLIT_PATTERN},
    "behavior": "Isolated",
    "invert": False,
}
BYTE_LEVEL_PRE_TOKENIZER = {
    "type": "ByteLevel",
    "add_prefix_space": False,
    "trim_offsets": True,
    "use_regex": False,
}
BYTE_LEVEL_TEMPLATE = (
    "{{- bos_token -}}{%- for message in messages -%}"
    "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + "
    "'<|im_end|>\n' -}}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"
)


def write_byte_level_bundle(
    root: Path,
    *,
    pre_tokenizer=None,
    normalizer=None,
    decoder=None,
    model_overrides=None,
    extra_added_tokens=(),
    chat_template=BYTE_LEVEL_TEMPLATE,
    write_jinja=False,
) -> None:
    alphabet = byte_level_alphabet()
    vocab = {"<|pad|>": 0, "<|startoftext|>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
    for character in alphabet:
        vocab[character] = len(vocab)
    space = alphabet[0x20]
    merges = [["a", "b"], [space, "ab"]]
    for piece in ("ab", space + "ab"):
        vocab[piece] = len(vocab)
    for left, right in (("p", "y"), ("py", "t"), ("pyt", "h"), ("pyth", "o"), ("pytho", "n")):
        vocab[left + right] = len(vocab)
        merges.append([left, right])
    added = [
        {"id": 0, "content": "<|pad|>", "special": True},
        {"id": 1, "content": "<|startoftext|>", "special": True},
        {"id": 2, "content": "<|im_start|>", "special": True},
        {"id": 3, "content": "<|im_end|>", "special": True},
        {"id": vocab["python"], "content": "python", "special": False, "normalized": True},
    ]
    for entry in added:
        entry.setdefault("normalized", False)
        for flag in ("single_word", "lstrip", "rstrip"):
            entry.setdefault(flag, False)
    for entry in extra_added_tokens:
        entry = dict(entry)
        entry["id"] = vocab.setdefault(entry["content"], len(vocab))
        added.append(entry)
    model = {
        "type": "BPE",
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": False,
        "vocab": vocab,
        "merges": merges,
    }
    model.update(model_overrides or {})
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer
        or {
            "type": "Sequence",
            "pretokenizers": [BYTE_LEVEL_SPLIT, BYTE_LEVEL_PRE_TOKENIZER],
        },
        "post_processor": {
            "type": "Sequence",
            "processors": [
                {
                    "type": "ByteLevel",
                    "add_prefix_space": True,
                    "trim_offsets": False,
                    "use_regex": True,
                },
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<|startoftext|>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                    ],
                    "pair": [],
                    "special_tokens": {
                        "<|startoftext|>": {
                            "id": "<|startoftext|>",
                            "ids": [1],
                            "tokens": ["<|startoftext|>"],
                        }
                    },
                },
            ],
        },
        "decoder": decoder
        or {
            "type": "Sequence",
            "decoders": [
                {
                    "type": "ByteLevel",
                    "add_prefix_space": True,
                    "trim_offsets": True,
                    "use_regex": True,
                }
            ],
        },
        "model": model,
    }
    root.mkdir(parents=True)
    (root / "tokenizer.json").write_text(
        json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8"
    )
    config = {
        "bos_token": "<|startoftext|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|pad|>",
    }
    if write_jinja:
        (root / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    else:
        config["chat_template"] = chat_template
    (root / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")


class TokenizerTableCompilerTests(unittest.TestCase):
    def test_merge_hash_finds_every_merge_by_linear_probing(self):
        self.assertEqual(COMPILER._merge_hash([]), ([], 0, 0))
        merges = sorted(
            (left, right, 1000 + left * 37 + right, left * 37 + right)
            for left in range(0, 300, 7)
            for right in range(0, 37, 3)
        )
        slots, mask, multiplier = COMPILER._merge_hash(merges)
        self.assertEqual(multiplier, COMPILER.MERGE_HASH_MULTIPLIER)
        self.assertEqual(len(slots), mask + 1)
        self.assertEqual(mask & (mask + 1), 0)
        self.assertGreaterEqual(len(slots), 2 * len(merges))
        self.assertEqual(sorted(slot for slot in slots if slot >= 0), list(range(len(merges))))

        def find(left, right):
            slot = (left * multiplier + right) & mask
            while slots[slot] >= 0:
                if merges[slots[slot]][:2] == (left, right):
                    return slots[slot]
                slot = (slot + 1) & mask
            return -1

        for index, merge in enumerate(merges):
            self.assertEqual(find(merge[0], merge[1]), index)
        self.assertEqual(find(1, 1), -1)
        # Token IDs near the int32 limit shrink the multiplier until the
        # hash cannot overflow.
        large = [(0x3FFFFFF0, 5, 9, 0)]
        _slots, _mask, multiplier = COMPILER._merge_hash(large)
        self.assertEqual(multiplier, 1)
        self.assertLessEqual(large[0][0] * multiplier + large[0][0], 0x7FFFFFFF)

    def test_compiles_deterministic_model_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(bundle)
            first = root / "first"
            second = root / "second"
            COMPILER.compile_bundle(bundle, first, symbol="tinyllama_tokenizer")
            COMPILER.compile_bundle(bundle, second, symbol="tinyllama_tokenizer")

            for name in ("tinyllama_tokenizer.h", "tinyllama_tokenizer.c", "manifest.json"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

            manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["compiler_abi"], COMPILER.COMPILER_ABI)
            self.assertEqual(manifest["vocab_count"], 264)
            self.assertEqual(manifest["merge_count"], 2)
            self.assertEqual(manifest["byte_token_count"], 256)
            self.assertEqual(manifest["normalizer"], {
                "prepend": "▁",
                "replace_from": " ",
                "replace_to": "▁",
            })
            self.assertEqual(manifest["special_token_ids"], {
                "bos": 1,
                "eos": 2,
                "unk": 0,
            })
            source = (first / "tinyllama_tokenizer.c").read_text(encoding="utf-8")
            self.assertIn("tinyllama_tokenizer_byte_token_ids[256]", source)
            self.assertIn("tinyllama_tokenizer_merge_left_token_ids[2]", source)
            self.assertIn("tinyllama_tokenizer_merge_ranks[2]", source)
            self.assertIn("tinyllama_tokenizer_merge_hash_slots[4]", source)
            self.assertIn(
                "model->merge_hash_slots = tinyllama_tokenizer_merge_hash_slots;",
                source,
            )
            self.assertIn("model->merge_hash_mask = 3;", source)
            self.assertIn(
                f"model->merge_hash_multiplier = {COMPILER.MERGE_HASH_MULTIPLIER};",
                source,
            )
            self.assertIn("tinyllama_tokenizer_piece_kinds[264]", source)
            self.assertEqual(
                [token["content"] for token in manifest["added_tokens"]],
                ["<unk>", "</s>", "<s>"],
            )
            self.assertEqual(manifest["decoder"], {
                "replace_from": "▁",
                "replace_to": " ",
                "strip": " ",
                "strip_start": 1,
            })
            self.assertEqual(manifest["chat_template"], {
                "roles": {"system": ["", ""], "user": ["", ""], "assistant": ["", ""]},
                "generation_prompt": "",
            })
            header = (first / "tinyllama_tokenizer.h").read_text(encoding="utf-8")
            self.assertIn("tinyllama_tokenizerInitializeChatTemplate", header)

    def test_compiles_role_literals_of_a_chat_template(self):
        template = (
            "{% for message in messages %}\n"
            "{% if message['role'] == 'user' %}\n"
            "{{ '<|user|>\n' + message['content'] + eos_token }}\n"
            "{% elif message['role'] == 'assistant' %}\n"
            "{{ '<|assistant|>\n' + message['content'] + eos_token }}\n"
            "{% endif %}\n"
            "{% if loop.last and add_generation_prompt %}\n"
            "{{ '<|assistant|>' }}\n"
            "{% endif %}\n"
            "{% endfor %}"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(bundle, chat_template=template)
            manifest_path = COMPILER.compile_bundle(bundle, root / "out", symbol="chat")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["chat_template"], {
                "roles": {
                    "user": ["<|user|>\n", "</s>\n"],
                    "assistant": ["<|assistant|>\n", "</s>\n"],
                },
                "generation_prompt": "<|assistant|>\n",
            })
            source = (root / "out" / "chat.c").read_text(encoding="utf-8")
            # The system role is not rendered: its literals are marked absent.
            self.assertIn("chat_chat_role_prefix_lengths[3] = {\n  -1, 9, 14,", source)

    def test_rejects_chat_template_that_transforms_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(
                bundle,
                chat_template="{% for message in messages %}{{ message['content'] | trim }}{% endfor %}",
            )
            with self.assertRaisesRegex(ValueError, "per-message concatenation"):
                COMPILER.compile_bundle(bundle, root / "output", symbol="bad")

    def test_rejects_added_token_straddling_a_template_literal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(
                bundle,
                chat_template="{% for message in messages %}{{ message['content'] + '/s>' }}{% endfor %}",
            )
            with self.assertRaisesRegex(ValueError, "straddle"):
                COMPILER.compile_bundle(bundle, root / "output", symbol="bad")

    def test_rejects_normalized_added_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(bundle, added_token_overrides={"normalized": True})
            with self.assertRaisesRegex(ValueError, "added token"):
                COMPILER.compile_bundle(bundle, root / "output", symbol="bad")

    def test_rejects_unsupported_normalizer_instead_of_approximating(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(bundle, normalizer={"type": "Lowercase"})
            with self.assertRaisesRegex(ValueError, "normalizer"):
                COMPILER.compile_bundle(bundle, root / "output", symbol="bad")

    def test_compiles_byte_level_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_byte_level_bundle(bundle)
            first = root / "first"
            second = root / "second"
            COMPILER.compile_bundle(bundle, first, symbol="lfm2_tokenizer")
            COMPILER.compile_bundle(bundle, second, symbol="lfm2_tokenizer")
            for name in ("lfm2_tokenizer.h", "lfm2_tokenizer.c", "manifest.json"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

            manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "byte_level")
            self.assertEqual(
                sorted(manifest["assets"]), ["tokenizer.json", "tokenizer_config.json"]
            )
            vocab_count = manifest["vocab_count"]
            self.assertEqual(vocab_count, 4 + 256 + 2 + 5)
            self.assertEqual(manifest["byte_token_count"], 256)
            self.assertEqual(manifest["merge_count"], 7)
            self.assertEqual(manifest["special_token_ids"], {"bos": 1, "eos": 3})
            self.assertEqual(
                manifest["pre_tokenizer"]["pattern"], COMPILER.BYTE_LEVEL_SPLIT_PATTERN
            )
            self.assertEqual(manifest["pre_tokenizer"]["class_range_count"], 1613)
            # Seven merges need three rank bits of the 31-bit merge queue key.
            self.assertEqual(manifest["max_encoder_symbols"], 0x7FFFFFFF >> 3)
            self.assertEqual(
                manifest["chat_template"],
                {
                    "bos": True,
                    "roles": {
                        role: [f"<|im_start|>{role}\n", "<|im_end|>\n"]
                        for role in ("system", "user", "assistant")
                    },
                    "generation_prompt": "<|im_start|>assistant\n",
                },
            )
            header = (first / "lfm2_tokenizer.h").read_text(encoding="utf-8")
            self.assertIn(f"#define LFM2_TOKENIZER_VOCAB_COUNT {vocab_count}\n", header)
            self.assertIn(
                f"#define LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS {0x7FFFFFFF >> 3}\n", header
            )
            self.assertIn("LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS", header)
            self.assertIn("lfm2_tokenizerInitializeChatTemplate", header)
            source = (first / "lfm2_tokenizer.c").read_text(encoding="utf-8")
            self.assertIn(
                "model->pre_tokenizer = UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_SPLIT;",
                source,
            )
            self.assertIn("model->scalar_count = 0;", source)
            self.assertIn("model->normalizer_prepend_scalar = -1;", source)
            self.assertIn("model->decoder_strip_scalar = -1;", source)
            self.assertIn("lfm2_tokenizer_split_class_starts[1613]", source)
            self.assertIn("model->split_fold_count = 17;", source)
            # Byte b encodes as the token of its byte-level character, which
            # is 4 + b in byte_level_alphabet order.
            self.assertIn(
                "lfm2_tokenizer_byte_token_ids[256] = {\n  4, 5, 6, 7, 8, 9, 10, 11,",
                source,
            )

    def test_byte_level_pieces_are_bytes_and_special_pieces_skippable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_byte_level_bundle(bundle)
            COMPILER.compile_bundle(bundle, root / "out", symbol="tok")
            source = (root / "out" / "tok.c").read_text(encoding="utf-8")
            # IDs 0-3 are special, 4.. are single byte-level characters.
            self.assertIn("tok_piece_kinds[267] = {\n  -4, -4, -4, -4, -3, -3,", source)
            # The pieces of "ab" and "Ġab" are the bytes "ab" and " ab".
            self.assertIn("97, 98, 32, 97,", source)
            manifest = json.loads((root / "out" / "manifest.json").read_text(encoding="utf-8"))
            # The longest piece is "<|startoftext|>" (15 bytes); a held
            # incomplete UTF-8 sequence can add three more units.
            self.assertEqual(manifest["max_piece_code_units"], 15 + 3)

    def test_byte_level_prefers_chat_template_jinja_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_byte_level_bundle(bundle, write_jinja=True)
            manifest_path = COMPILER.compile_bundle(bundle, root / "out", symbol="tok")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertIn("chat_template.jinja", manifest["assets"])
            self.assertEqual(
                manifest["chat_template"]["generation_prompt"], "<|im_start|>assistant\n"
            )

    def test_byte_level_omitted_empty_first_system_message_is_recorded(self):
        template = (
            "{{- bos_token -}}{%- if messages[0]['role'] == 'system' -%}"
            "{%- if messages[0]['content'] -%}{{- '<|im_start|>system\n' + "
            "messages[0]['content'] + '<|im_end|>\n' -}}{%- endif -%}"
            "{%- set messages = messages[1:] -%}{%- endif -%}"
            "{%- for message in messages -%}{{- '<|im_start|>' + message['role'] + "
            "'\n' + message['content'] + '<|im_end|>\n' -}}{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_byte_level_bundle(bundle, chat_template=template)
            manifest_path = COMPILER.compile_bundle(bundle, root / "out", symbol="tok")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["chat_template"]["omits_empty_first_system"])

    def test_byte_level_rejects_other_split_regex(self):
        split = dict(BYTE_LEVEL_SPLIT, pattern={"Regex": r"\s+|\S+"})
        self._assert_byte_level_rejected(
            "Split regex",
            pre_tokenizer={
                "type": "Sequence",
                "pretokenizers": [split, BYTE_LEVEL_PRE_TOKENIZER],
            },
        )

    def test_byte_level_rejects_other_split_behavior(self):
        for overrides in ({"behavior": "Removed"}, {"invert": True}):
            split = dict(BYTE_LEVEL_SPLIT, **overrides)
            self._assert_byte_level_rejected(
                "Split",
                pre_tokenizer={
                    "type": "Sequence",
                    "pretokenizers": [split, BYTE_LEVEL_PRE_TOKENIZER],
                },
            )

    def test_byte_level_rejects_prefix_space_and_builtin_regex(self):
        for overrides in ({"add_prefix_space": True}, {"use_regex": True}):
            byte_level = dict(BYTE_LEVEL_PRE_TOKENIZER, **overrides)
            self._assert_byte_level_rejected(
                "ByteLevel pre-tokenizer",
                pre_tokenizer={
                    "type": "Sequence",
                    "pretokenizers": [BYTE_LEVEL_SPLIT, byte_level],
                },
            )

    def test_byte_level_rejects_unsupported_normalizers(self):
        # NFC, Replace(\s+) and Lowercase in this order are supported
        # (tests/infrastructure/udontokenizers_normalizer_oracle.py); others are not.
        for normalizer in (
            {"type": "NFKC"},
            {"type": "Sequence", "normalizers": [{"type": "Lowercase"}, {"type": "NFC"}]},
            {"type": "Replace", "pattern": {"String": " "}, "content": "_"},
        ):
            self._assert_byte_level_rejected("normalizer", normalizer=normalizer)

    def test_byte_level_rejects_other_decoders(self):
        self._assert_byte_level_rejected(
            "decoder", decoder={"type": "Sequence", "decoders": [{"type": "Fuse"}]}
        )

    def test_byte_level_rejects_other_bpe_options(self):
        for overrides in (
            {"byte_fallback": True},
            {"ignore_merges": True},
            {"dropout": 0.1},
            {"continuing_subword_prefix": "##"},
            # No suffix token for any byte; an unk_token outside the vocabulary.
            {"end_of_word_suffix": "</w>"},
            {"unk_token": "<|absent|>"},
        ):
            self._assert_byte_level_rejected("BPE", model_overrides=overrides)

    def test_byte_level_rejects_stripped_added_tokens(self):
        self._assert_byte_level_rejected(
            "added token",
            extra_added_tokens=[
                {
                    "content": "<|x|>",
                    "special": True,
                    "normalized": False,
                    "lstrip": True,
                    "rstrip": False,
                    "single_word": False,
                }
            ],
        )

    def test_byte_level_rejects_overlapping_normalized_added_tokens(self):
        # A raw token that contains a normalized one is matched in a different
        # order by Hugging Face's two added-token passes.
        self._assert_byte_level_rejected(
            "overlap",
            extra_added_tokens=[
                {
                    "content": "<|python|>",
                    "special": True,
                    "normalized": False,
                    "lstrip": False,
                    "rstrip": False,
                    "single_word": False,
                }
            ],
        )

    def _assert_byte_level_rejected(self, message, **options):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_byte_level_bundle(bundle, **options)
            with self.assertRaisesRegex(ValueError, message):
                COMPILER.compile_bundle(bundle, root / "output", symbol="bad")

    def test_sentencepiece_rejects_a_pre_tokenizer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(bundle)
            path = bundle / "tokenizer.json"
            tokenizer = json.loads(path.read_text(encoding="utf-8"))
            tokenizer["pre_tokenizer"] = {"type": "Metaspace"}
            path.write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pre-tokenizer"):
                COMPILER.compile_bundle(bundle, root / "output", symbol="bad")

    def test_sentencepiece_zeroes_the_pre_tokenizer_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_bundle(bundle)
            COMPILER.compile_bundle(bundle, root / "out", symbol="tok")
            source = (root / "out" / "tok.c").read_text(encoding="utf-8")
            self.assertIn(
                "model->pre_tokenizer = UDONTOKENIZERS_PRE_TOKENIZER_NONE;", source
            )
            self.assertIn("model->split_class_count = 0;", source)
            self.assertIn("model->split_fold_count = 0;", source)


if __name__ == "__main__":
    unittest.main()
