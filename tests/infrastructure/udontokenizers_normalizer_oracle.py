"""Native oracle test of the UdonTokenizers normalizer against Hugging Face.

Synthetic ByteLevel bundles (tokenizer_synthetic_bundles.py) declare NFC,
Replace(\\s+ -> " "), Lowercase and their sequence (the normalizer of the
CLIP tokenizer). Their tables are compiled and linked with udontokenizers.c
into a generated C harness, which compares udontokenizersNormalizeRaw with
`normalizer.normalize_str` on every code point alone, on seeded random text
over the code points the tables touch, and on edge cases. It also checks
that invalid UTF-16 and a too small output or workspace fail explicitly,
and that an unsupported normalizer is rejected by the table compiler.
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

# The compiler refuses what UdonTokenizers does not implement.
for rejected in (
    {"type": "NFKC"},
    {"type": "Sequence", "normalizers": [LOWERCASE, NFC]},
    {"type": "Replace", "pattern": {"Regex": "\\s"}, "content": " "},
    {"type": "Replace", "pattern": {"String": " "}, "content": "_"},
    {"type": "Sequence", "normalizers": [NFC, NFC]},
):
    directory = bundles.write_bundle(output / "rejected", normalizer=rejected)
    try:
        table_compiler.compile_bundle(directory, output / "rejected-tables", symbol="rejected")
    except ValueError as error:
        assert "normalizer" in str(error), error
    else:
        raise AssertionError(f"accepted unsupported normalizer {rejected}")

tables = table_compiler.load_normalizer_tables()
pool = sorted(
    {code_point for code_point, _ in tables["decompositions"]}
    | {code_point for code_point, _ in tables["classes"]}
    | {value for triple in tables["compositions"] for value in triple}
    | {code_point for code_point, _ in tables["lowercase"]}
    | set(tables["whitespace"])
    | set(range(0x41, 0x5B))
    | {0x1100, 0x1112, 0x1161, 0x1175, 0x11A7, 0x11A8, 0x11C2, 0xAC00, 0xAC01, 0xD7A3}
    | {0x1F600, 0x20BB7, 0x10400, 0x1E900}
)
edge_cases = [
    "",
    "A photograph of an astronaut riding a horse",
    "Ünïcödé  ÀÉÎÕÜ\tñ\n\r x　y z",
    "ΣΑΣ ὈΔΥΣΣΕΎΣ ẞ İstanbul ǅ ﬃ Ⅻ",
    "ȩ́ ą́ 각 가 각",
    "̀ͅ ́́a ொ ဦီ",
    "\U0001d15e\U0001d165 \U00011938 \U0001f600 \U00010400",
    "   ",
    "̀",
]
generator = random.Random(20261203)
random_cases = [
    "".join(chr(generator.choice(pool)) for _ in range(generator.randrange(1, 12)))
    for _ in range(20000)
]

cases = bundles.CaseWriter()
symbols = []
generated = output / "generated"
for name, normalizer in VARIANTS.items():
    symbol = f"normalizer_{name}"
    directory = bundles.write_bundle(output / "bundles" / name, normalizer=normalizer)
    table_compiler.compile_bundle(directory, generated / name, symbol=symbol)
    symbols.append((symbol, name))
    reference = Tokenizer.from_file(str(directory / "tokenizer.json")).normalizer
    differing = []
    for code_point in range(0x110000):
        if 0xD800 <= code_point <= 0xDFFF:
            continue
        expected = reference.normalize_str(chr(code_point))
        if expected != chr(code_point):
            differing.append((code_point, bundles.utf16_units(expected)))
    cases.word(len(differing))
    for code_point, units in differing:
        cases.word(code_point)
        cases.sequence(units)
    texts = edge_cases + random_cases
    cases.word(len(texts))
    for text in texts:
        cases.sequence(bundles.utf16_units(text))
        cases.sequence(bundles.utf16_units(reference.normalize_str(text)))
output.mkdir(parents=True, exist_ok=True)
case_path = output / "cases.bin"
cases.write(case_path)

lines = [bundles.HARNESS_PRELUDE]
lines += [f'#include "{name}/{symbol}.h"' for symbol, name in symbols]
lines += [
    "#define WORDS (1 << 16)",
    "static int32_t workspace[WORDS];",
    "static int32_t units[WORDS];",
    "static uint16_t text[WORDS];",
    "",
    "static int check_model(const udontokenizers_model_t *model, const char *label) {",
    "  int failures = 0;",
    "  int32_t differing = next_word();",
    "  int32_t next = differing ? next_word() : -1;",
    "  int32_t index;",
    "  int32_t cases;",
    "  long code_point;",
    "  for (code_point = 0; code_point < 0x110000; ++code_point) {",
    "    int32_t input[2];",
    "    int32_t length;",
    "    int32_t count = -1;",
    "    const int32_t *expected = input;",
    "    int32_t expected_count;",
    "    udon_string_native_t string;",
    "    udontokenizersStatus_t status;",
    "    if (code_point >= 0xd800 && code_point <= 0xdfff)",
    "      continue;",
    "    if (code_point < 0x10000) {",
    "      input[0] = (int32_t)code_point;",
    "      length = 1;",
    "    } else {",
    "      input[0] = 0xd800 + (int32_t)((code_point - 0x10000) >> 10);",
    "      input[1] = 0xdc00 + (int32_t)((code_point - 0x10000) & 0x3ff);",
    "      length = 2;",
    "    }",
    "    expected_count = length;",
    "    if (code_point == next) {",
    "      expected_count = next_sequence(&expected);",
    "      --differing;",
    "      next = differing ? next_word() : -1;",
    "    }",
    "    string = make_string(text, input, length);",
    "    status = udontokenizersNormalizeRaw(model, &string, units, WORDS, &count, workspace, WORDS);",
    "    if (compare(label, code_point, status, units, count, expected, expected_count) && ++failures > 20)",
    "      return failures;",
    "  }",
    "  cases = next_word();",
    "  for (index = 0; index < cases; ++index) {",
    "    const int32_t *input;",
    "    const int32_t *expected;",
    "    int32_t length = next_sequence(&input);",
    "    int32_t expected_count = next_sequence(&expected);",
    "    int32_t count = -1;",
    "    udon_string_native_t string = make_string(text, input, length);",
    "    udontokenizersStatus_t status = udontokenizersNormalizeRaw(model, &string, units, WORDS, &count, workspace, WORDS);",
    "    if (compare(label, index, status, units, count, expected, expected_count) && ++failures > 20)",
    "      return failures;",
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
    "    /* Explicit failures: unpaired surrogates, a short output, a short",
    "     * workspace. */",
    "    static const uint16_t lone[] = {0x61, 0xd800, 0x62};",
    "    static const uint16_t trailing[] = {0x61, 0xdc00};",
    "    static const uint16_t composed[] = {0x1e69, 0x1e69};",
    "    udon_string_native_t string = {lone, 3};",
    "    int32_t count = -1;",
    "    if (udontokenizersNormalizeRaw(&model, &string, units, WORDS, &count, workspace, WORDS) != UDONTOKENIZERS_STATUS_INVALID_UTF16)",
    "      ++failures;",
    "    string.data = trailing;",
    "    string.length = 2;",
    "    if (udontokenizersNormalizeRaw(&model, &string, units, WORDS, &count, workspace, WORDS) != UDONTOKENIZERS_STATUS_INVALID_UTF16)",
    "      ++failures;",
    "    string.data = composed;",
    "    if (udontokenizersNormalizeRaw(&model, &string, units, 1, &count, workspace, WORDS) != UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "    /* U+1E69 decomposes to three code points, two of which wait. */",
    "    if (udontokenizersNormalizeRaw(&model, &string, units, WORDS, &count, workspace, 2) != UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "    if (udontokenizersNormalizeRaw(&model, &string, units, WORDS, &count, workspace, 12) != UDONTOKENIZERS_STATUS_SUCCESS || count != 2 || units[0] != 0x1e69)",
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
assert result.returncode == 0, f"normalizer oracle failures: {result.returncode}"
print(
    "udontokenizers_normalizer_oracle=passed "
    f"models={len(symbols)} texts={len(edge_cases) + len(random_cases)}"
)
