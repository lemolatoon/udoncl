"""Native oracle test of UdonTokenizers encoding with a normalizer.

Synthetic ByteLevel bundles (tokenizer_synthetic_bundles.py) declare NFC,
Replace(\\s+ -> " "), Lowercase and their sequence, the raw special tokens
`<s>`/`</s>` and the normalized added token `hello`. Their tables are
compiled and linked with udontokenizers.c into a generated C harness, which
compares the token IDs with Hugging Face `Tokenizer.encode` with and without
special tokens: raw added tokens are matched on the raw text, each text
between them is normalized, and normalized added tokens are matched on the
normalized text. Every text is encoded whole (udontokenizersEncodeRaw) and in
bounded slices (one code unit per Append, one unit of work per Step). The
harness also checks that invalid UTF-16 and appended text beyond the
workspace fail explicitly.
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
NFC, WHITESPACE, LOWERCASE = bundles.NFC, bundles.WHITESPACE, bundles.LOWERCASE
VARIANTS = {
    "nfc": NFC,
    "whitespace": {"type": "Sequence", "normalizers": [WHITESPACE]},
    "lowercase": LOWERCASE,
    "clip": {"type": "Sequence", "normalizers": [NFC, WHITESPACE, LOWERCASE]},
}

edge_cases = [
    "",
    "hello",
    "HELLO",
    "HeLLo world, hello!",
    "<s>",
    "<S> </S> </s>",
    "<s>hello</s>",
    "  <s>  Hello  </s>  ",
    "othello Othello",
    "héllo héllo",
    "helló helló",
    "́<s>́ e<s>́",
    "ＨＥＬＬＯ hello",
    "A photograph of an astronaut riding a horse",
    "Ünïcödé  ÀÉÎÕÜ\tñ\n\r x　y z",
    "ΣΑΣ ὈΔΥΣΣΕΎΣ ẞ İstanbul ǅ ﬃ",
    "각 각 \U0001f600 \U00010400 \U00011938",
    "it's 2024: 3.14 + 42 = don't   stop\n\n\nnow",
    " \n ",
]
fragments = [
    "<s>", "</s>", "hello", "HELLO", "Hello", "hel", "lo", " ", "  ", "\n", "\t", "　",
    "é", "́", "̣̇", "s", "ṩ", "ab", "AB", "123", "'s", "'LL", "!?",
    "Σ", "İ", "ﬃ", "\U0001f600", "가", "가", "ᆨ", "Å",
    "Å", "Å",
]
generator = random.Random(20261204)
random_cases = [
    "".join(generator.choice(fragments) for _ in range(generator.randrange(1, 10)))
    for _ in range(3000)
]
texts = edge_cases + random_cases

cases = bundles.CaseWriter()
symbols = []
generated = output / "generated"
for name, normalizer in VARIANTS.items():
    symbol = f"normalized_{name}"
    directory = bundles.write_bundle(output / "bundles" / name, normalizer=normalizer)
    table_compiler.compile_bundle(directory, generated / name, symbol=symbol)
    symbols.append((symbol, name))
    reference = Tokenizer.from_file(str(directory / "tokenizer.json"))
    cases.word(len(texts))
    for text in texts:
        cases.sequence(bundles.utf16_units(text))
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
    "static uint16_t text[WORDS];",
    "",
    "/* One code unit per Append and one unit of work per Step. */",
    "static udontokenizersStatus_t encode_sliced(const udontokenizers_model_t *model,",
    "                                            udon_string_t string, int32_t special,",
    "                                            int32_t *count) {",
    "  udontokenizers_encoder_t encoder;",
    "  int32_t position = 0;",
    "  int32_t finished = 0;",
    "  int32_t index;",
    "  udontokenizersStatus_t status =",
    "      udontokenizersEncoderBeginRaw(model, &encoder, workspace, WORDS, special);",
    "  while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
    "    status = udontokenizersEncoderAppendPartRaw(model, &encoder, string, &position, 1,",
    "                                                &finished, workspace);",
    "  finished = 0;",
    "  while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
    "    status = udontokenizersEncoderStepRaw(model, &encoder, workspace, 1, &finished);",
    "  if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "    status = udontokenizersEncoderFinishRaw(model, &encoder, workspace, count);",
    "  for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < *count; ++index)",
    "    ids[index] = workspace[index];",
    "  return status;",
    "}",
    "",
    "static int check_model(const udontokenizers_model_t *model, const char *label) {",
    "  int failures = 0;",
    "  int32_t cases = next_word();",
    "  int32_t index;",
    "  for (index = 0; index < cases; ++index) {",
    "    const int32_t *input;",
    "    const int32_t *expected[2];",
    "    int32_t length = next_sequence(&input);",
    "    int32_t expected_count[2];",
    "    int32_t special;",
    "    udon_string_native_t string = make_string(text, input, length);",
    "    expected_count[1] = next_sequence(&expected[1]);",
    "    expected_count[0] = next_sequence(&expected[0]);",
    "    for (special = 0; special < 2; ++special) {",
    "      int32_t count = -1;",
    "      udontokenizersStatus_t status;",
    "      if (special) {",
    "        status = udontokenizersEncodeRaw(model, &string, ids, WORDS, &count, workspace, WORDS);",
    "      } else {",
    "        udontokenizers_encoder_t encoder;",
    "        status = udontokenizersEncoderBeginRaw(model, &encoder, workspace, WORDS, 0);",
    "        if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "          status = udontokenizersEncoderAppendRaw(model, &encoder, &string, workspace);",
    "        if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
    "          status = udontokenizersEncoderFinishRaw(model, &encoder, workspace, &count);",
    "        if (status == UDONTOKENIZERS_STATUS_SUCCESS) {",
    "          int32_t at;",
    "          for (at = 0; at < count; ++at)",
    "            ids[at] = workspace[at];",
    "        }",
    "      }",
    "      if (compare(label, index * 4 + special, status, ids, count, expected[special],",
    "                  expected_count[special]) && ++failures > 20)",
    "        return failures;",
    "      count = -1;",
    "      status = encode_sliced(model, &string, special, &count);",
    "      if (compare(label, index * 4 + 2 + special, status, ids, count, expected[special],",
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
    ]
lines += [
    "  {",
    "    /* Explicit failures: an unpaired surrogate and appended text beyond",
    "     * the workspace. */",
    "    static const uint16_t lone[] = {0x61, 0xd800, 0x62};",
    "    static const uint16_t letters[] = {0x61, 0x62, 0x63, 0x64, 0x65};",
    "    udon_string_native_t string = {lone, 3};",
    "    int32_t count = -1;",
    "    if (udontokenizersEncodeRaw(&model, &string, ids, WORDS, &count, workspace, WORDS) !=",
    "        UDONTOKENIZERS_STATUS_INVALID_UTF16)",
    "      ++failures;",
    "    /* A workspace of 12 words holds 4 appended code points. */",
    "    string.data = letters;",
    "    string.length = 5;",
    "    if (udontokenizersEncodeRaw(&model, &string, ids, WORDS, &count, workspace, 12) !=",
    "        UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "    string.length = 3;",
    "    if (udontokenizersEncodeRaw(&model, &string, ids, WORDS, &count, workspace, 24) !=",
    "            UDONTOKENIZERS_STATUS_SUCCESS || count != 4)",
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
assert result.returncode == 0, f"normalized encode oracle failures: {result.returncode}"
print(
    "udontokenizers_normalized_encode_oracle=passed "
    f"models={len(symbols)} texts={len(texts)}"
)
