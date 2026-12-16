"""Native oracle test of UdonTokenizers truncation and padding.

udontokenizersEncoderFinishPaddedRaw must equal Hugging Face
`enable_truncation(max_length)` with `enable_padding(length=max_length,
pad_id=...)`: the text's tokens are cut on the right to leave room for the
post processor's special tokens, then padded on the right to max_length.
Synthetic bundles (tokenizer_synthetic_bundles.py) cover no trailing
special token, one, two, and RobertaProcessing on a CLIP-shaped bundle,
each at several lengths; the pinned CLIP ViT-L/14 tokenizer is checked at
its model_max_length 77 with its pad token, through the defines the table
compiler writes. IDs are compared with and without special tokens, whole
and after bounded Steps. Lengths below the special tokens or beyond the
workspace fail explicitly.
"""

import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys

from tokenizers import Tokenizer


root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
compiler_path = Path(sys.argv[3]).resolve()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bundles = load("tokenizer_synthetic_bundles", root / "tests/infrastructure/tokenizer_synthetic_bundles.py")
fetch = load("fetch_clip_tokenizer", root / "scripts/fetch_clip_tokenizer.py")
table_compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
CLIP_NORMALIZER = {"type": "Sequence", "normalizers": [bundles.NFC, bundles.WHITESPACE, bundles.LOWERCASE]}
SPECIAL_TOKENS = {
    "<s>": {"id": "<s>", "ids": [256], "tokens": ["<s>"]},
    "</s>": {"id": "</s>", "ids": [257], "tokens": ["</s>"]},
}


def special(name: str) -> dict:
    return {"SpecialToken": {"id": name, "type_id": 0}}


def template(*trailing: str) -> dict:
    single = [special("<s>"), {"Sequence": {"id": "A", "type_id": 0}}, *(special(name) for name in trailing)]
    return {"type": "TemplateProcessing", "single": single, "pair": single, "special_tokens": SPECIAL_TOKENS}


SYNTHETIC = {
    "bos_only": dict(post_processor=template()),
    "one_suffix": dict(post_processor=template("</s>")),
    "two_suffixes": dict(post_processor=template("</s>", "</s>")),
    "roberta_clip": dict(
        post_processor={
            "type": "RobertaProcessing", "sep": ["</s>", 257], "cls": ["<s>", 256],
            "trim_offsets": False, "add_prefix_space": False,
        },
        pre_tokenizer=bundles.words_pre_tokenizer(None),
        normalizer=CLIP_NORMALIZER,
        end_of_word=True,
    ),
}
LENGTHS = (3, 4, 5, 8, 16)
PAD = 257

fragments = ["hello", "lo", "l", " ", "  ", "<s>", "</s>", "HELLO", "'s", "!", "1", "é", "ab"]
generator = random.Random(20261209)
texts = ["", " ", "hello", "a", "ab", "abc", "hello world", "x" * 40] + [
    "".join(generator.choice(fragments) for _ in range(generator.randrange(1, 12)))
    for _ in range(600)
]
clip_texts = [
    "",
    "a photo of a cat",
    "A photograph of an astronaut riding a horse",
    " ".join(["a beautiful landscape with mountains and rivers"] * 12),
    " ".join(["cat"] * 74),
    " ".join(["cat"] * 75),
    " ".join(["cat"] * 76),
    " ".join(["cat"] * 77),
    "café \U0001f600 日本, it's 8k!!!",
] + [
    " ".join(generator.choice(["cat", "dog", "photo", "of", "a", ",", "8k", "(best:1.2)"])
             for _ in range(generator.randrange(1, 120)))
    for _ in range(300)
]


def write_cases(cases, reference: Tokenizer, length: int, pad: int, values) -> None:
    reference.enable_truncation(length)
    reference.enable_padding(length=length, pad_id=pad)
    cases.word(length)
    cases.word(pad)
    bundles.write_encode_cases(cases, reference, values)


cases = bundles.CaseWriter()
symbols = []
generated = output / "generated"
for name, options in SYNTHETIC.items():
    symbol = f"padding_{name}"
    directory = bundles.write_bundle(output / "bundles" / name, **options)
    table_compiler.compile_bundle(directory, generated / name, symbol=symbol)
    symbols.append((symbol, name))
    cases.word(len(LENGTHS))
    for length in LENGTHS:
        write_cases(cases, Tokenizer.from_file(str(directory / "tokenizer.json")), length, PAD, texts)
bundle = fetch.ensure(fetch.default_cache())
manifest = json.loads(
    table_compiler.compile_bundle(bundle, generated / "clip", symbol="clip_tokenizer").read_text(
        encoding="utf-8"
    )
)
assert manifest["model_max_length"] == 77 and manifest["pad_token_id"] == 49407, manifest
cases.word(1)
write_cases(cases, Tokenizer.from_file(str(bundle / "tokenizer.json")), 77, 49407, clip_texts)
output.mkdir(parents=True, exist_ok=True)
case_path = output / "cases.bin"
cases.write(case_path)

lines = [bundles.HARNESS_PRELUDE]
lines += [f'#include "{name}/{symbol}.h"' for symbol, name in symbols]
lines += [
    '#include "clip/clip_tokenizer.h"',
    "#define WORDS (6 << 10)",
    "static int32_t workspace[WORDS];",
    "static int32_t ids[WORDS];",
    "static uint16_t text[WORDS];",
    "",
    "/* Encodes with max_work units per Step, then truncates and pads. */",
    "static udontokenizersStatus_t encode_padded(const udontokenizers_model_t *model,",
    "                                            udon_string_t string, int32_t special,",
    "                                            int32_t max_work, int32_t length,",
    "                                            int32_t pad, int32_t *count) {",
    "  udontokenizers_encoder_t encoder;",
    "  int32_t finished = 0;",
    "  int32_t index;",
    "  udontokenizersStatus_t status =",
    "      udontokenizersEncoderBeginRaw(model, &encoder, workspace, WORDS, special);",
    "  if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "    status = udontokenizersEncoderAppendRaw(model, &encoder, string, workspace);",
    "  while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
    "    status = udontokenizersEncoderStepRaw(model, &encoder, workspace, max_work, &finished);",
    "  if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "    status = udontokenizersEncoderFinishPaddedRaw(model, &encoder, workspace, length, pad,",
    "                                                  count);",
    "  for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < *count; ++index)",
    "    ids[index] = workspace[index];",
    "  return status;",
    "}",
    "",
    "static int check_padded(const udontokenizers_model_t *model, const char *label) {",
    "  int failures = 0;",
    "  int32_t lengths = next_word();",
    "  int32_t round;",
    "  for (round = 0; round < lengths; ++round) {",
    "    int32_t length = next_word();",
    "    int32_t pad = next_word();",
    "    int32_t cases = next_word();",
    "    int32_t index;",
    "    for (index = 0; index < cases; ++index) {",
    "      const int32_t *input;",
    "      const int32_t *expected[2];",
    "      int32_t size = next_sequence(&input);",
    "      int32_t expected_count[2];",
    "      int32_t special;",
    "      udon_string_native_t string = make_string(text, input, size);",
    "      expected_count[1] = next_sequence(&expected[1]);",
    "      expected_count[0] = next_sequence(&expected[0]);",
    "      for (special = 0; special < 2; ++special) {",
    "        int32_t count = -1;",
    "        udontokenizersStatus_t status = encode_padded(model, &string, special, 0x7fffffff,",
    "                                                      length, pad, &count);",
    "        if (compare(label, (round * 100000 + index) * 4 + special, status, ids, count,",
    "                    expected[special], expected_count[special]))",
    "          ++failures;",
    "        count = -1;",
    "        status = encode_padded(model, &string, special, 1, length, pad, &count);",
    "        if (compare(label, (round * 100000 + index) * 4 + 2 + special, status, ids, count,",
    "                    expected[special], expected_count[special]))",
    "          ++failures;",
    "      }",
    "    }",
    "  }",
    "  return failures;",
    "}",
    "",
    "int main(int argc, char **argv) {",
    "  udontokenizers_model_t model;",
    "  int failures = 0;",
    "  if (argc < 2 || !load_cases(argv[1])) {",
    '    fprintf(stderr, "cannot read the cases\\n");',
    "    return 2;",
    "  }",
]
for symbol, name in symbols:
    lines += [
        f"  {symbol}InitializeModel(&model);",
        f'  failures += check_padded(&model, "{name}");',
    ]
lines += [
    "  clip_tokenizerInitializeModel(&model);",
    "  if (CLIP_TOKENIZER_MODEL_MAX_LENGTH != 77 || CLIP_TOKENIZER_PAD_TOKEN_ID != 49407)",
    "    ++failures;",
    '  failures += check_padded(&model, "clip");',
    "  {",
    "    /* Explicit failures: a length below the special tokens, a length",
    "     * beyond the workspace, and an encoder that failed. */",
    "    static const uint16_t letters[] = {0x61, 0x62};",
    "    udon_string_native_t string = {letters, 2};",
    "    udontokenizers_encoder_t encoder;",
    "    int32_t count = -1;",
    "    if (encode_padded(&model, &string, 1, 0x7fffffff, 1, 0, &count) !=",
    "        UDONTOKENIZERS_STATUS_INVALID_ARGUMENT)",
    "      ++failures;",
    "    if (encode_padded(&model, &string, 0, 0x7fffffff, 0, 0, &count) !=",
    "            UDONTOKENIZERS_STATUS_SUCCESS || count != 0)",
    "      ++failures;",
    "    if (encode_padded(&model, &string, 1, 0x7fffffff, WORDS / 6 + 1, 0, &count) !=",
    "        UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "    if (udontokenizersEncoderBeginRaw(&model, &encoder, workspace, 12, 1) !=",
    "            UDONTOKENIZERS_STATUS_SUCCESS ||",
    "        udontokenizersEncoderAppendRaw(&model, &encoder, &string, workspace) !=",
    "            UDONTOKENIZERS_STATUS_SUCCESS ||",
    "        udontokenizersEncoderFinishPaddedRaw(&model, &encoder, workspace, 2, 0, &count) !=",
    "            UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "  }",
    "  return failures > 100 ? 100 : failures;",
    "}",
    "",
]
harness = output / "harness.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = bundles.compile_harness(
    compiler_path, root, output,
    [harness, *(generated / name / f"{symbol}.c" for symbol, name in symbols), generated / "clip" / "clip_tokenizer.c"],
    [generated],
)
result = subprocess.run([str(executable), str(case_path)])
assert result.returncode == 0, f"padding oracle failures: {result.returncode}"
print(
    "udontokenizers_padding_oracle=passed "
    f"models={len(symbols) + 1} texts={len(texts)} clip_texts={len(clip_texts)}"
)
