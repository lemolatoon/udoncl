"""Native oracle test of the UdonTokenizers word pre-tokenizer.

Synthetic ByteLevel bundles (tokenizer_synthetic_bundles.py) declare the
pre-tokenizer of the CLIP tokenizer: Split on
`'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+` with
behavior Removed and invert, so whitespace is dropped, then ByteLevel with
use_regex true (left out, the default), true or false. Their tables are
compiled and linked with udontokenizers.c into a generated C harness, which
compares udontokenizersPreTokenizeSpansRaw with `pre_tokenize_str` and the
token IDs with `Tokenizer.encode`, on every code point between letters,
apostrophes and numbers, and on seeded random and edge-case text. The
Python side checks that each Hugging Face piece is the ByteLevel image of
its span, so ByteLevel's own regex keeps every piece whole. The table
compiler must reject the other Split variants.
"""

import importlib.util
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
table_compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
WORDS_SPLIT = bundles.WORDS_SPLIT
CLIP_NORMALIZER = {"type": "Sequence", "normalizers": [bundles.NFC, bundles.WHITESPACE, bundles.LOWERCASE]}
VARIANTS = {
    "words_default": (bundles.words_pre_tokenizer(None), None),
    "words_regex": (bundles.words_pre_tokenizer(True), None),
    "words_plain": (bundles.words_pre_tokenizer(False), None),
    "words_clip": (bundles.words_pre_tokenizer(None), CLIP_NORMALIZER),
}


def split_variant(pattern, behavior, invert, use_regex=True):
    pre_tokenizer = bundles.words_pre_tokenizer(use_regex)
    pre_tokenizer["pretokenizers"][0] = {
        "type": "Split", "pattern": {"Regex": pattern}, "behavior": behavior, "invert": invert,
    }
    return pre_tokenizer


# The compiler refuses what UdonTokenizers does not implement.
for rejected in (
    split_variant(WORDS_SPLIT, "Removed", False),
    split_variant(WORDS_SPLIT, "Isolated", True),
    split_variant(WORDS_SPLIT, "MergedWithPrevious", True),
    split_variant(WORDS_SPLIT.replace("[\\p{N}]", "[\\p{N}]+"), "Removed", True),
    split_variant(bundles.GPT4_SPLIT, "Isolated", False, use_regex=True),
    {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"String": " "}, "behavior": "Removed", "invert": True},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
    ]},
    {"type": "Sequence", "pretokenizers": [
        split_variant(WORDS_SPLIT, "Removed", True)["pretokenizers"][0],
        {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},
    ]},
):
    directory = bundles.write_bundle(output / "rejected", pre_tokenizer=rejected)
    try:
        table_compiler.compile_bundle(directory, output / "rejected-tables", symbol="rejected")
    except ValueError as error:
        assert "pre-tokenizer" in str(error) or "Split" in str(error), error
    else:
        raise AssertionError(f"accepted unsupported pre-tokenizer {rejected}")

alphabet = bundles.byte_level_alphabet()


def byte_level(text: str) -> str:
    return "".join(alphabet[value] for value in text.encode("utf-8"))


def utf16_offset(text: str, index: int) -> int:
    return bundles.utf16_length(text[:index])


edge_cases = [
    "",
    " ",
    "  \t\n\r 　  ",
    "a photograph of an astronaut riding a horse",
    "A Photograph, OF an astronaut; riding: a horse!!",
    "it's they're we've I'm you'll he'd don't",
    "IT'S THEY'RE WE'VE I'M YOU'LL HE'D DON'T",
    "'s 't 're 've 'm 'll 'd 'r 'v 'l 'x '",
    "'re'll'd's 'rx 'vx 'lx 'R 'Re ''s '''re",
    "!'s ?'re -'ll a'rb a'r",
    "2024-12-03 3.14159 1,000,000 ١٢٣ ⅧⅨ ½",
    "hello, world... (yes) [no] {maybe} <s> </s>",
    "Ünïcödé Σασ 日本語 한국어 العربية",
    "é àb ́̂ x⃝",
    "\U0001f600\U0001f680 \U0001f469‍\U0001f4bb #tag @user",
    "tab\tnew\nline\r\nend",
    "hellohello hello'shello",
]
fragments = [
    "'", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'r", "'v", "'l", "'S", "'RE",
    "r", "e", "v", "l", "s", "hello", "HELLO", "ab", " ", "  ", "\n", "\t", "　",
    "1", "23", "١", "½", "!", "?!", ".", "-", "́", "é", "Σ",
    "日", "\U0001f600", "‍", "<s>", "</s>", "_",
]
generator = random.Random(20261205)
random_cases = [
    "".join(generator.choice(fragments) for _ in range(generator.randrange(1, 12)))
    for _ in range(4000)
]
texts = edge_cases + random_cases
# Every code point between a letter, an apostrophe and a number, 64 code
# points per text.
code_points = [code_point for code_point in range(0x110000) if not 0xD800 <= code_point <= 0xDFFF]
code_point_texts = [
    "".join(
        "a" + chr(code_point) + "'" + chr(code_point) + "1" + chr(code_point) + " "
        for code_point in code_points[begin : begin + 64]
    )
    for begin in range(0, len(code_points), 64)
]

cases = bundles.CaseWriter()
symbols = []
generated = output / "generated"
for name, (pre_tokenizer, normalizer) in VARIANTS.items():
    symbol = f"pre_tokenizer_{name}"
    directory = bundles.write_bundle(
        output / "bundles" / name, normalizer=normalizer, pre_tokenizer=pre_tokenizer
    )
    table_compiler.compile_bundle(directory, generated / name, symbol=symbol)
    symbols.append((symbol, name))
    reference = Tokenizer.from_file(str(directory / "tokenizer.json"))
    # The spans of every code point text; IDs of the others and a sample.
    sample = code_point_texts if name == "words_default" else code_point_texts[::97]
    all_texts = [(text, True) for text in texts]
    all_texts += [(text, index % 37 == 0) for index, text in enumerate(sample)]
    cases.word(len(all_texts))
    for text, check_ids in all_texts:
        spans = []
        for piece, (start, end) in reference.pre_tokenizer.pre_tokenize_str(text):
            assert piece == byte_level(text[start:end]), (name, text, piece)
            spans += [utf16_offset(text, start), utf16_offset(text, end)]
        cases.sequence(bundles.utf16_units(text))
        cases.sequence(spans)
        cases.word(int(check_ids))
        if check_ids:
            cases.sequence(reference.encode(text, add_special_tokens=True).ids)
            cases.sequence(reference.encode(text, add_special_tokens=False).ids)
output.mkdir(parents=True, exist_ok=True)
case_path = output / "cases.bin"
cases.write(case_path)

lines = [bundles.HARNESS_PRELUDE]
lines += [f'#include "{name}/{symbol}.h"' for symbol, name in symbols]
lines += [
    "#define WORDS (6 << 12)",
    "static int32_t workspace[WORDS];",
    "static int32_t ids[WORDS];",
    "static int32_t spans[WORDS];",
    "static int32_t starts[WORDS];",
    "static int32_t ends[WORDS];",
    "static uint16_t text[WORDS];",
    "",
    "static int check_model(const udontokenizers_model_t *model, const char *label) {",
    "  int failures = 0;",
    "  int32_t cases = next_word();",
    "  int32_t index;",
    "  for (index = 0; index < cases; ++index) {",
    "    const int32_t *input;",
    "    const int32_t *expected_spans;",
    "    const int32_t *expected[2];",
    "    int32_t length = next_sequence(&input);",
    "    int32_t span_count = next_sequence(&expected_spans);",
    "    int32_t expected_count[2];",
    "    int32_t count = -1;",
    "    int32_t piece;",
    "    int32_t special;",
    "    udon_string_native_t string = make_string(text, input, length);",
    "    udontokenizersStatus_t status;",
    "    int32_t check_ids;",
    "    status = udontokenizersPreTokenizeSpansRaw(model, &string, starts, ends, WORDS, &count);",
    "    for (piece = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && piece < count; ++piece) {",
    "      spans[2 * piece] = starts[piece];",
    "      spans[2 * piece + 1] = ends[piece];",
    "    }",
    "    if (compare(label, index * 3, status, spans, 2 * count, expected_spans, span_count) &&",
    "        ++failures > 20)",
    "      return failures;",
    "    check_ids = next_word();",
    "    if (!check_ids)",
    "      continue;",
    "    expected_count[1] = next_sequence(&expected[1]);",
    "    expected_count[0] = next_sequence(&expected[0]);",
    "    for (special = 0; special < 2; ++special) {",
    "      udontokenizers_encoder_t encoder;",
    "      count = -1;",
    "      status = udontokenizersEncoderBeginRaw(model, &encoder, workspace, WORDS, special);",
    "      if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "        status = udontokenizersEncoderAppendRaw(model, &encoder, &string, workspace);",
    "      if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "        status = udontokenizersEncoderFinishRaw(model, &encoder, workspace, &count);",
    "      for (piece = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && piece < count; ++piece)",
    "        ids[piece] = workspace[piece];",
    "      if (compare(label, index * 3 + 1 + special, status, ids, count, expected[special],",
    "                  expected_count[special]) && ++failures > 20)",
    "        return failures;",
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
        f'  failures += check_model(&model, "{name}");',
        "  if (failures)",
        "    return failures;",
    ]
lines += [
    "  {",
    "    /* Explicit failures: an unpaired surrogate and too few spans. */",
    "    static const uint16_t lone[] = {0x61, 0xd800, 0x62};",
    "    static const uint16_t words[] = {0x61, 0x20, 0x62, 0x20, 0x63};",
    "    udon_string_native_t string = {lone, 3};",
    "    int32_t count = -1;",
    "    if (udontokenizersPreTokenizeSpansRaw(&model, &string, starts, ends, WORDS, &count) !=",
    "        UDONTOKENIZERS_STATUS_INVALID_UTF16)",
    "      ++failures;",
    "    string.data = words;",
    "    string.length = 5;",
    "    if (udontokenizersPreTokenizeSpansRaw(&model, &string, starts, ends, 2, &count) !=",
    "        UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "  }",
    "  return failures;",
    "}",
    "",
]
harness = output / "harness.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = bundles.compile_harness(
    compiler_path, root, output, [harness, *(generated / name / f"{symbol}.c" for symbol, name in symbols)],
    [generated],
)
result = subprocess.run([str(executable), str(case_path)])
assert result.returncode == 0, f"word pre-tokenizer oracle failures: {result.returncode}"
print(
    "udontokenizers_words_oracle=passed "
    f"models={len(symbols)} texts={len(texts)} code_points={len(code_point_texts)}"
)
